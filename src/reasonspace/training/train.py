"""Train matched answer-only, visual-target and position-target Qwen2.5-VL models."""
import argparse
import contextlib
import fcntl
import hashlib
from importlib import metadata
import json
import math
import os
from pathlib import Path
import random
import tempfile
import time

import torch
from transformers import Qwen2_5_VLConfig, Qwen2_5_VLForConditionalGeneration

from ..models.image_processor import load_image_processor
from .dataset import CONDITIONS, collate_inputs, load_training_rows, prepare_processor
from ..models.vlm import TrainingModel
from .visual_targets import load_or_build_targets, visual_target_sensitivity


DEFAULT_MODEL = "Qwen/Qwen2.5-VL-3B-Instruct"
DEFAULT_REVISION = "66285546d2b821cf421d4f5eb2576359d3770cd3"


def file_hash(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def training_image_hash(directory, rows):
    paths = {row["input"]["image"] for row in rows}
    for row in rows:
        paths.update(row["target"].get("frames", []))
    digest = hashlib.sha256()
    for name in sorted(paths):
        digest.update(name.encode() + b"\0")
        digest.update(bytes.fromhex(file_hash(directory / name)))
    return digest.hexdigest()


def identify_base(model, revision):
    folder = Path(model)
    if folder.is_dir():
        folder = folder.resolve()
        files = sorted(p for p in folder.iterdir() if p.is_file() and (
            p.suffix in {".json", ".safetensors", ".jinja", ".txt", ".model", ".bin"}))
        if not any(p.suffix in {".safetensors", ".bin"} for p in files):
            raise ValueError(f"No local model weights in {folder}")
        digest = hashlib.sha256()
        for path in files:
            digest.update(f"{path.name}\0{file_hash(path)}\n".encode())
        return {"model": str(folder), "revision": None, "identity": digest.hexdigest()}
    requested = revision or (DEFAULT_REVISION if model == DEFAULT_MODEL else "main")
    config = Qwen2_5_VLConfig.from_pretrained(model, revision=requested)
    resolved = getattr(config, "_commit_hash", None)
    if not resolved:
        raise ValueError(f"Cannot resolve an immutable revision for {model!r}")
    return {"model": model, "revision": resolved, "identity": resolved}


def resolve_device(name):
    name = ("cuda" if torch.cuda.is_available() else "cpu") if name == "auto" else name
    if name == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA was requested, but this PyTorch installation cannot see a CUDA device.")
    return torch.device(name)


def build_model(spec, device):
    torch.manual_seed(spec["seed"])
    base = spec["base"]
    path = base["model"]
    if base["revision"] is None and identify_base(path, None)["identity"] != base["identity"]:
        raise ValueError("Local backbone or processor files changed since this run was configured.")
    kwargs = {"revision": base["revision"]} if base["revision"] else {}
    processor = load_image_processor(path, **kwargs)
    slot_ids, answer_ids = prepare_processor(processor)
    dtype = getattr(torch, spec["dtype"]) if device.type == "cuda" else torch.float32
    raw = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        path, dtype=dtype, attn_implementation="sdpa", **kwargs)
    raw.config.use_cache = False
    if spec.get("gradient_checkpointing", False):
        raw.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model = TrainingModel(raw, spec["condition"], slot_ids, answer_ids,
                          rank=spec["rank"], alpha=spec["alpha"],
                          lora_targets=spec.get("lora_targets", ("q_proj", "v_proj"))).to(device)
    return model, processor


def trainable_parameters(model):
    return {name: param for name, param in model.named_parameters() if param.requires_grad}


def restore_weights(model, saved):
    live = trainable_parameters(model)
    if live.keys() != saved.keys():
        raise ValueError("Checkpoint trainable tensors do not match the current architecture.")
    with torch.no_grad():
        for name, parameter in live.items():
            if parameter.shape != saved[name].shape:
                raise ValueError(f"Checkpoint shape mismatch for {name}")
            parameter.copy_(saved[name])


def load_for_inference(run_dir, device="auto"):
    device = resolve_device(str(device))
    checkpoint = torch.load(Path(run_dir) / "last.pt", map_location="cpu", weights_only=True)
    model, processor = build_model(checkpoint["spec"], device)
    restore_weights(model, checkpoint["weights"])
    return model.eval(), processor


def replace_file(path, writer):
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix="." + path.name,
                                     delete=False) as handle:
        temp_path = Path(handle.name)
    try:
        writer(temp_path)
        os.replace(temp_path, path)
    finally:
        temp_path.unlink(missing_ok=True)


def dump_json(path, value):
    replace_file(path, lambda p: p.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8"))


def write_metrics(directory, history):
    replace_file(directory / "metrics.jsonl", lambda p: p.write_text(
        "".join(json.dumps(entry) + "\n" for entry in history), encoding="utf-8"))


def save_state(directory, model, optimizer, spec, history, device):
    state = {
        "format_version": 1, "spec": spec, "step": len(history), "history": history,
        "weights": {n: p.detach().cpu() for n, p in trainable_parameters(model).items()},
        "optimizer": optimizer.state_dict(),
        "torch_rng": torch.get_rng_state(),
        "cuda_rng": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
        "python_rng": random.getstate(),
    }
    replace_file(directory / "last.pt", lambda p: torch.save(state, p))
    write_metrics(directory, history)


@contextlib.contextmanager
def own_output(directory):
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / ".train.lock").open("a+") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f"Another process is training in {directory}") from exc
        yield


def position_targets(rows, device):
    return torch.tensor([[6 * (r - 1) + c - 1 for r, c in row["target"]["positions"]]
                         for row in rows], dtype=torch.long, device=device)


def train(args):
    device = resolve_device(args.device)
    dtype = args.dtype
    if dtype == "auto":
        dtype = "bfloat16" if device.type == "cuda" else "float32"
    if dtype == "bfloat16" and (device.type != "cuda" or not torch.cuda.is_bf16_supported()):
        raise ValueError("This device does not support the requested CUDA bfloat16 mode.")
    base = identify_base(args.model, args.revision)
    rows = load_training_rows(args.data_dir, args.condition, limit=args.limit)
    if not rows:
        raise ValueError("Training manifest is empty.")
    spec = {
        "base": base, "condition": args.condition, "dtype": dtype,
        "seed": args.seed, "rank": args.rank, "alpha": args.alpha,
        "aux_weight": 0.0 if args.condition == "A_answer" else args.aux_weight,
        "gradient_checkpointing": args.gradient_checkpointing,
        "learning_rate": args.learning_rate, "weight_decay": args.weight_decay,
        "batch_size": args.batch_size, "grad_accum": args.grad_accum, "n_examples": len(rows),
        "training_png_sha256": training_image_hash(args.data_dir, rows),
        "manifest_sha256": file_hash(args.data_dir / (args.condition + ".jsonl")),
    }
    directory = args.output_dir
    checkpoint_file = directory / "last.pt"
    with own_output(directory):
        if (checkpoint_file.exists() or (directory / "run.json").exists()) and not args.resume:
            raise FileExistsError(f"A run already exists in {directory}. Use --resume or a new directory.")
        if args.resume and not checkpoint_file.exists():
            if not (directory / "run.json").exists():
                raise FileNotFoundError(f"No run to resume in {directory}")
            if json.loads((directory / "run.json").read_text())["spec"] != spec:
                raise ValueError("New options differ from the interrupted run.")
            print("Restarting before the first saved update.", flush=True)
        checkpoint = None
        if args.resume and checkpoint_file.exists():
            checkpoint = torch.load(checkpoint_file, map_location="cpu", weights_only=True)
            if checkpoint["spec"] != spec:
                raise ValueError("Resume requires the same data, model, objective and optimizer settings.")
        model, processor = build_model(spec, device)
        params = trainable_parameters(model)
        optimizer = torch.optim.AdamW(params.values(), lr=args.learning_rate,
                                      weight_decay=args.weight_decay)
        history = []
        update_size = args.batch_size * args.grad_accum
        per_epoch = math.ceil(len(rows) / update_size)
        total_steps = per_epoch * args.epochs
        if args.max_steps:
            total_steps = min(total_steps, args.max_steps)
        if checkpoint is not None:
            restore_weights(model, checkpoint["weights"])
            optimizer.load_state_dict(checkpoint["optimizer"])
            history = list(checkpoint["history"])
            if len(history) != checkpoint["step"]:
                raise ValueError("Checkpoint and metric counts disagree.")
        if len(history) >= total_steps:
            write_metrics(directory, history)
            print(f"Already at update {len(history)} (requested {total_steps}).", flush=True)
            return
        cache = None
        cache_seconds = 0.0
        run = {"spec": spec, "trainable_parameters": sum(p.numel() for p in params.values()),
               "aux_head_parameters": sum(p.numel() for n, p in params.items() if n.startswith("aux_head.")),
               "versions": {name: metadata.version(name) for name in ("torch", "transformers", "peft", "pillow")},
               "processor_backend": type(processor.image_processor).__name__,
               "middle_block_one_based": model.middle_block,
               "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
               "requested_updates": total_steps, "epochs": args.epochs}
        dump_json(directory / "run.json", run)
        if args.condition == "B_visual":
            started = time.perf_counter()
            cache = load_or_build_targets(model.backbone, processor, args.data_dir, rows,
                                         args.visual_cache or directory / "visual-targets.pt",
                                         {"source": base, "dtype": dtype}, args.frame_batch_size)
            cache_seconds = time.perf_counter() - started
            run["visual_target_sensitivity"] = visual_target_sensitivity(args.data_dir, rows, cache)
        run["visual_cache_seconds_this_invocation"] = cache_seconds
        dump_json(directory / "run.json", run)
        random.seed(args.seed)
        torch.manual_seed(args.seed)
        if checkpoint is not None:
            torch.set_rng_state(checkpoint["torch_rng"])
            random.setstate(checkpoint["python_rng"])
            if device.type == "cuda" and checkpoint["cuda_rng"] is not None:
                torch.cuda.set_rng_state(checkpoint["cuda_rng"], device)
            del checkpoint
        model.train()
        active_epoch = None
        order = []
        for update in range(len(history), total_steps):
            epoch, group = divmod(update, per_epoch)
            if epoch != active_epoch:
                order = torch.randperm(len(rows), generator=torch.Generator().manual_seed(
                    args.seed + epoch)).tolist()
                active_epoch = epoch
            indices = order[group * update_size:(group + 1) * update_size]
            optimizer.zero_grad(set_to_none=True)
            totals = {"loss": 0.0, "answer_loss": 0.0, "aux_loss": 0.0}
            correct = 0
            if device.type == "cuda":
                torch.cuda.synchronize(device)
                torch.cuda.reset_peak_memory_stats(device)
            started = time.perf_counter()
            for offset in range(0, len(indices), args.batch_size):
                batch_ids = indices[offset:offset + args.batch_size]
                batch = [rows[i] for i in batch_ids]
                inputs = {k: v.to(device) for k, v in
                          collate_inputs(processor, args.data_dir, batch).items()}
                labels = torch.tensor([r["target"]["answer_index"] for r in batch], device=device)
                auxiliary = None
                if cache is not None:
                    auxiliary = cache[batch_ids].to(device)
                elif args.condition == "C_position":
                    auxiliary = position_targets(batch, device)
                out = model(inputs, answer_index=labels, auxiliary=auxiliary,
                            aux_weight=spec["aux_weight"])
                weight = len(batch) / len(indices)
                (out["loss"] * weight).backward()
                for key in totals:
                    if out.get(key) is not None:
                        totals[key] += float(out[key].detach()) * weight
                correct += int((out["logits"].detach().argmax(-1) == labels).sum())
            gradient_norm = torch.nn.utils.clip_grad_norm_(params.values(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            entry = {"step": update + 1, "epoch": epoch + 1, "examples": len(indices), **totals,
                     "accuracy": correct / len(indices), "gradient_norm": float(gradient_norm),
                     "seconds": time.perf_counter() - started,
                     "peak_allocated_mib": (torch.cuda.max_memory_allocated(device) / 2**20
                                           if device.type == "cuda" else None)}
            history.append(entry)
            print(json.dumps(entry), flush=True)
            if (update + 1) % args.save_every == 0 or update + 1 == total_steps:
                save_state(directory, model, optimizer, spec, history, device)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--condition", choices=CONDITIONS, required=True)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--revision", help="Hub revision (default checkpoint is pinned)")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--dtype", choices=("auto", "float32", "bfloat16"), default="auto")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--max-steps", type=int, help="cap optimizer updates across all epochs")
    parser.add_argument("--limit", type=int, help="use only the first N manifest rows")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--seed", type=int, default=4776)
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--alpha", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--aux-weight", type=float, default=0.1)
    parser.add_argument("--visual-cache", type=Path)
    parser.add_argument("--frame-batch-size", type=int, default=4)
    parser.add_argument("--save-every", type=int, default=25)
    parser.add_argument("--gradient-checkpointing", action="store_true",
                        help="reduce activation memory by recomputing decoder layers during backward")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if any(x is not None and x < 1 for x in (args.limit, args.max_steps, args.batch_size,
            args.grad_accum, args.epochs, args.rank, args.alpha, args.frame_batch_size, args.save_every)):
        parser.error("counts must be positive")
    if not all(math.isfinite(v) for v in (args.learning_rate, args.weight_decay, args.aux_weight)) or (
            args.learning_rate <= 0 or args.weight_decay < 0 or args.aux_weight < 0):
        parser.error("invalid learning rate, weight decay or auxiliary weight")
    train(args)


if __name__ == "__main__":
    main()
