"""Train A/B/C from fixed saved images and labels; never generate new data.

Pipeline: parse_args -> load_training_rows -> build_model -> optimizer updates
-> checkpoint/log writing -> training-set fit diagnostics. The Qwen backbone
is frozen except for injected decoder LoRA; learned slots and B/C heads train.
A uses final-answer CE, B adds visual targets, C adds position targets.
Original views are the default. Optional epoch validation uses val.jsonl.
Final test scoring is a separate command.
Entry point: python -m src.train --data-dir data/train-v2 --condition A_answer ..."""

import argparse
import contextlib
import fcntl
import hashlib
import json
import math
import os
import random
import tempfile
import time
from importlib import metadata
from pathlib import Path

import torch
from torch.nn import functional as F


from .dataset import (
    CONDITIONS,
    collate_inputs,
    load_training_rows,
    parse_variants,
    prepare_processor,
)

DEFAULT_MODEL = "Qwen/Qwen2.5-VL-3B-Instruct"
DEFAULT_REVISION = "66285546d2b821cf421d4f5eb2576359d3770cd3"


# Run identity, model construction and checkpoint utilities
def file_hash(path):
    """Return a SHA-256 digest of the exact file bytes."""
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def training_image_hash(directory, rows):
    """Hash selected initial-image bytes for training-run provenance."""
    paths = {row["input"]["image"] for row in rows}
    for row in rows:
        paths.update(row["target"].get("frames", []))
    digest = hashlib.sha256()
    for name in sorted(paths):
        digest.update(name.encode() + b"\0")
        digest.update(bytes.fromhex(file_hash(directory / name)))
    return digest.hexdigest()


def identify_base(model, revision):
    """Record the base model identity/revision used to construct this run."""
    folder = Path(model)
    if folder.is_dir():
        folder = folder.resolve()
        files = sorted(
            p
            for p in folder.iterdir()
            if p.is_file()
            and (
                p.suffix
                in {".json", ".safetensors", ".jinja", ".txt", ".model", ".bin"}
            )
        )
        if not any(p.suffix in {".safetensors", ".bin"} for p in files):
            raise ValueError(f"No local model weights in {folder}")
        digest = hashlib.sha256()
        for path in files:
            digest.update(f"{path.name}\0{file_hash(path)}\n".encode())
        return {"model": str(folder), "revision": None, "identity": digest.hexdigest()}
    requested = revision or (DEFAULT_REVISION if model == DEFAULT_MODEL else "main")
    from transformers import Qwen2_5_VLConfig

    config = Qwen2_5_VLConfig.from_pretrained(model, revision=requested)
    resolved = getattr(config, "_commit_hash", None)
    if not resolved:
        raise ValueError(f"Cannot resolve an immutable revision for {model!r}")
    return {"model": model, "revision": resolved, "identity": resolved}


def resolve_device(name):
    """Resolve auto/cpu/cuda and reject an unavailable explicit CUDA device."""
    name = ("cuda" if torch.cuda.is_available() else "cpu") if name == "auto" else name
    if name == "cuda" and not torch.cuda.is_available():
        raise ValueError(
            "CUDA was requested, but this PyTorch installation cannot see a CUDA device."
        )
    return torch.device(name)


def build_model(spec, device):
    """Load the Qwen backbone/processor and attach the configured LoRA, slots and heads."""
    from transformers import Qwen2_5_VLForConditionalGeneration
    from .model import TrainingModel, load_image_processor

    torch.manual_seed(spec["seed"])
    base = spec["base"]
    path = base["model"]
    if (
        base["revision"] is None
        and identify_base(path, None)["identity"] != base["identity"]
    ):
        raise ValueError(
            "Local backbone or processor files changed since this run was configured."
        )
    kwargs = {"revision": base["revision"]} if base["revision"] else {}
    processor = load_image_processor(path, **kwargs)
    processor.coordinate_mode = spec.get("answer_format") == "digits"
    slot_ids, answer_ids = prepare_processor(processor)
    dtype = getattr(torch, spec["dtype"]) if device.type == "cuda" else torch.float32
    raw = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        path, dtype=dtype, attn_implementation="sdpa", **kwargs
    )
    raw.config.use_cache = False
    if spec.get("gradient_checkpointing", False):
        raw.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )
    model = TrainingModel(
        raw,
        spec["condition"],
        slot_ids,
        answer_ids,
        rank=spec["rank"],
        alpha=spec["alpha"],
        lora_targets=spec.get("lora_targets", ("q_proj", "v_proj")),
    ).to(device)
    if spec.get("visual_target") == "spatial" and spec["condition"] == "B_visual":
        head = torch.nn.Linear(
            model.aux_head.in_features,
            36 * spec.get("spatial_width", 32),
            device=device,
            dtype=torch.float32,
        )
        torch.nn.init.zeros_(head.weight)
        torch.nn.init.zeros_(head.bias)
        model.aux_head = head
    return model, processor


def trainable_parameters(model):
    """Return named trainable tensors for optimization and checkpoint storage."""
    return {
        name: param for name, param in model.named_parameters() if param.requires_grad
    }


def restore_weights(model, saved):
    """Restore saved trainable tensors, rejecting missing or incompatible shapes."""
    live = trainable_parameters(model)
    if live.keys() != saved.keys():
        raise ValueError(
            "Checkpoint trainable tensors do not match the current architecture."
        )
    with torch.no_grad():
        for name, parameter in live.items():
            if parameter.shape != saved[name].shape:
                raise ValueError(f"Checkpoint shape mismatch for {name}")
            parameter.copy_(saved[name])


def checkpoint_path(location):
    """Resolve a run directory or checkpoint path, including historical layouts."""
    path = Path(location)
    if path.is_file():
        return path
    for name in ("last.pt", "weights.pt"):
        if (path / name).is_file():
            return path / name
    raise FileNotFoundError(f"No last.pt or weights.pt in {path}")


def load_for_inference(run_dir, device="auto"):
    """Rebuild a saved run and restore weights for evaluation without training."""
    device = resolve_device(str(device))
    checkpoint = torch.load(
        checkpoint_path(run_dir), map_location="cpu", weights_only=True
    )
    spec = dict(checkpoint["spec"])
    if (
        checkpoint.get("format") == "reasonspace-spatial-pilot-v2"
        and spec["condition"] == "B_visual"
    ):
        spec.update(visual_target="spatial", spatial_width=checkpoint["width"])
    model, processor = build_model(spec, device)
    restore_weights(model, checkpoint["weights"])
    return model.eval(), processor


def replace_file(path, writer):
    """Atomically publish a file written through the supplied writer callback."""
    with tempfile.NamedTemporaryFile(
        dir=path.parent, prefix="." + path.name, delete=False
    ) as handle:
        temp_path = Path(handle.name)
    try:
        writer(temp_path)
        os.replace(temp_path, path)
    finally:
        temp_path.unlink(missing_ok=True)


def dump_json(path, value):
    """Atomically write a JSON document with readable indentation."""
    replace_file(
        path,
        lambda p: p.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8"),
    )


def write_metrics(directory, history):
    """Rewrite the current update history as a JSONL metrics file."""
    replace_file(
        directory / "metrics.jsonl",
        lambda p: p.write_text(
            "".join(json.dumps(entry) + "\n" for entry in history), encoding="utf-8"
        ),
    )


def save_state(directory, model, optimizer, spec, history, device, epoch_history=None):
    """Save trainable weights, optimizer, RNG state and histories for exact resumption."""
    state = {
        "format_version": 2,
        "spec": spec,
        "step": len(history),
        "history": history,
        "epoch_history": list(epoch_history or []),
        "weights": {
            n: p.detach().cpu() for n, p in trainable_parameters(model).items()
        },
        "optimizer": optimizer.state_dict(),
        "torch_rng": torch.get_rng_state(),
        "cuda_rng": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
        "python_rng": random.getstate(),
    }
    replace_file(directory / "last.pt", lambda p: torch.save(state, p))
    write_metrics(directory, history)


@contextlib.contextmanager
def own_output(directory):
    """Lock a run directory to prevent concurrent writers from corrupting checkpoints."""
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / ".train.lock").open("a+") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f"Another process is training in {directory}") from exc
        yield


def position_targets(rows, device):
    """Encode four post-move coordinates per example as device-local 0..35 classes."""
    return torch.tensor(
        [[6 * (r - 1) + c - 1 for r, c in row["target"]["positions"]] for row in rows],
        dtype=torch.long,
        device=device,
    )


def dataset_fingerprint(root, rows):
    """Validate saved manifest bytes and images; never generate or edit a dataset."""
    root = Path(root)
    digest = hashlib.sha256(json.dumps(rows, sort_keys=True).encode())
    names = {r["input"]["image"] for r in rows}
    for row in rows:
        names.update(row["target"].get("frames", []))
    for name in ("metadata.json", "train.jsonl", "hold.jsonl"):
        if (root / name).is_file():
            names.add(name)
    for name in sorted(names):
        path = (root / name).resolve()
        if Path(name).is_absolute() or not path.is_relative_to(root.resolve()):
            raise ValueError("Input outside dataset")
        digest.update(name.encode() + b"\0" + bytes.fromhex(file_hash(path)))
    return digest.hexdigest()


def learning_rate_at(step, total, peak, warmup, minimum):
    """One-based optimizer step. The last warmup update uses the peak LR."""
    if step <= warmup:
        return peak * step / warmup
    first_peak = max(1, warmup)
    fraction = (step - first_peak) / max(1, total - first_peak)
    return minimum + (peak - minimum) * (1 + math.cos(math.pi * fraction)) / 2


def answer_loss(records):
    """Mean final-answer cross entropy, comparable across all three objectives."""
    if "digit_ce" in records[0]:
        return math.fsum(r["digit_ce"] for r in records) / len(records)
    if any(row["choice_logits"] is None for row in records):
        raise ValueError("Nonfinite answer logits during epoch scoring")
    logits = torch.tensor([row["choice_logits"] for row in records], dtype=torch.float64)
    labels = torch.tensor([row["answer_index"] for row in records])
    return F.cross_entropy(logits, labels).item()


def save_best(directory, model, spec, row):
    checkpoint = dict(spec=spec, epoch=row["epoch"], val_loss=row["val_loss"],
                      val_accuracy=row["val_accuracy"],
                      weights={k: v.detach().cpu() for k, v in trainable_parameters(model).items()})
    replace_file(directory / "best.pt", lambda path: torch.save(checkpoint, path))


# Fixed-data training pipeline
def train(args):
    """Run the fixed-data optimizer loop and persist progress.

    Load and fingerprint data, construct the Qwen backbone plus adapters,
    optionally prepare B targets, resume compatible state, then optimize the
    chosen objective. Optionally score the fixed validation set after each epoch."""
    from .evaluate import score_rows

    # 1. Resolve runtime and load the existing selected manifest
    device = resolve_device(args.device)
    dtype = args.dtype
    if dtype == "auto":
        dtype = (
            "bfloat16"
            if device.type == "cuda" and torch.cuda.is_bf16_supported()
            else "float32"
        )
    if dtype == "bfloat16" and (
        device.type != "cuda" or not torch.cuda.is_bf16_supported()
    ):
        raise ValueError("CUDA bfloat16 unavailable")
    rows = load_training_rows(
        args.data_dir, args.condition, args.limit, args.manifest, variants=args.variants
    )
    manifest = args.manifest or (
        args.condition + ".jsonl"
        if (args.data_dir / (args.condition + ".jsonl")).exists()
        else "train.jsonl"
    )
    base = identify_base(args.model, args.revision)
    metadata_path = args.data_dir / "metadata.json"
    metadata_data = (
        json.loads(metadata_path.read_text()) if metadata_path.exists() else {}
    )
    axis_labels = metadata_data.get("configuration", {}).get("axis_labels", False)
    spec = dict(
        base=base,
        condition=args.condition,
        dtype=dtype,
        seed=args.seed,
        rank=args.rank,
        alpha=args.alpha,
        lora_targets=args.lora_targets,
        aux_weight=0.0 if args.condition == "A_answer" else args.aux_weight,
        gradient_checkpointing=args.gradient_checkpointing,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        batch_size=args.batch_size,
        grad_accum=args.grad_accum,
        n_examples=len(rows),
        variants=args.variants if args.variants is not None else "all",
        manifest_sha256=file_hash(args.data_dir / manifest),
        dataset_sha256=dataset_fingerprint(args.data_dir, rows),
        visual_target=args.visual_target,
        spatial_width=args.spatial_width,
        axis_labels=axis_labels,
        runner="fixed-data-v1",
    )
    spec["answer_format"] = "digits"
    spec["axis_labels"] = metadata_data.get("axis_labels", axis_labels)
    if args.visual_target != "pooled":
        raise ValueError("Experiment 3 uses the historical pooled target only")
    update_size = args.batch_size * args.grad_accum
    per_epoch = math.ceil(len(rows) / update_size)
    planned_steps = per_epoch * args.epochs
    if args.lr_schedule == "cosine":
        warmup = min(planned_steps - 1, round(planned_steps * args.warmup_ratio))
        spec.update(lr_schedule="cosine", planned_steps=planned_steps,
                    warmup_steps=warmup, min_lr=args.min_lr)
    validation = None
    if args.validate_each_epoch:
        validation = load_training_rows(args.data_dir, "A_answer", manifest="val.jsonl",
                                        variants=args.variants)
        train_ids = {row["family_id"] for row in rows}
        if any(row["family_id"] in train_ids for row in validation):
            raise ValueError("Training and validation families overlap")
        spec.update(val_sha256=dataset_fingerprint(args.data_dir, validation),
                    val_manifest_sha256=file_hash(args.data_dir / "val.jsonl"),
                    val_examples=len(validation))
    from .coords import class_index
    for row in rows + (validation or []):
        target = row["target"]
        if target["positions"][-1] != row["input"]["choices"][target["answer_index"]]:
            raise ValueError("Endpoint label mismatch")
    directory = args.output_dir
    with own_output(directory):
        saved = None
        if args.resume:
            if not (directory / "last.pt").is_file():
                raise FileNotFoundError("No current-run last.pt to resume")
            saved = torch.load(
                directory / "last.pt", map_location="cpu", weights_only=True
            )
            if saved["spec"] != spec:
                raise ValueError(
                    "Resume requires the same data, images, model and training settings"
                )
        elif (directory / "last.pt").exists() or (directory / "run.json").exists():
            raise FileExistsError("Use a new output directory or --resume")
        # 2. Construct the backbone/adapters and restore compatible training state
        model, processor = build_model(spec, device)
        params = trainable_parameters(model)
        optimizer = torch.optim.AdamW(
            params.values(), lr=args.learning_rate, weight_decay=args.weight_decay
        )
        history = []
        epochs = []
        if saved is not None:
            restore_weights(model, saved["weights"])
            optimizer.load_state_dict(saved["optimizer"])
            history = list(saved["history"])
            epochs = list(saved.get("epoch_history", []))
            if len(history) != saved["step"]:
                raise ValueError("Checkpoint history disagrees with saved step")
        total_steps = planned_steps
        best_loss = math.inf
        if validation and epochs:
            best = min(epochs, key=lambda row: row["val_loss"])
            best_loss = best["val_loss"]
            # Recover a best checkpoint interrupted just after last.pt was published.
            if best["updates"] == len(history):
                save_best(directory, model, spec, best)
            elif not (directory / "best.pt").is_file():
                raise FileNotFoundError("Missing best.pt from an earlier validation epoch")
        if args.max_steps:
            total_steps = min(total_steps, args.max_steps)
        if len(history) > total_steps:
            raise ValueError("Checkpoint exceeds requested update budget")
        write_metrics(directory, history)
        # 3. Prepare optional B targets; A does not encode target frames
        visual = None
        focus = None
        if args.condition == "B_visual":
            from .targets import SpatialTargets, load_or_build_targets, slot_errors

            if args.visual_target == "pooled":
                visual = load_or_build_targets(
                    model.backbone,
                    processor,
                    args.data_dir,
                    rows,
                    args.visual_cache or directory / "visual-targets.pt",
                    {"source": base, "dtype": dtype},
                    args.frame_batch_size,
                )
            else:
                if not all("start" in r.get("state", {}) for r in rows):
                    raise ValueError(
                        "Spatial targets need saved initial state in a paired manifest"
                    )
                scenes = [
                    dict(
                        r["state"],
                        image=r["input"]["image"],
                        frames=r["target"]["frames"],
                        positions=r["target"]["positions"],
                    )
                    for r in rows
                ]
                encoder = SpatialTargets(
                    model.visual,
                    processor.image_processor,
                    args.data_dir,
                    seed=args.seed,
                    width=args.spatial_width,
                    axis_labels=axis_labels,
                )
                visual, focus = encoder.build(scenes)
                rms = float(
                    slot_errors(torch.zeros_like(visual), visual, focus).mean().sqrt()
                )
                if not math.isfinite(rms) or rms <= 0:
                    raise ValueError("Invalid visual target scale")
                visual = visual / rms
                del encoder
        run = dict(
            spec=spec,
            trainable_parameters=sum(p.numel() for p in params.values()),
            aux_head_parameters=sum(
                p.numel() for n, p in params.items() if n.startswith("aux_head.")
            ),
            versions={
                n: metadata.version(n)
                for n in ("torch", "transformers", "peft", "pillow")
            },
            middle_block_one_based=model.middle_block,
            requested_updates=total_steps,
            epochs=args.epochs,
            data_dir=str(args.data_dir.resolve()),
            manifest=manifest,
        )
        dump_json(directory / "run.json", run)
        random.seed(args.seed)
        torch.manual_seed(args.seed)
        if saved is not None:
            torch.set_rng_state(saved["torch_rng"])
            random.setstate(saved["python_rng"])
            if device.type == "cuda" and saved["cuda_rng"] is not None:
                torch.cuda.set_rng_state(saved["cuda_rng"], device)
            del saved
        # 4. Optimize the fixed objective, log progress and save resumable state
        for update in range(len(history), total_steps):
            epoch, group = divmod(update, per_epoch)
            order = torch.randperm(
                len(rows), generator=torch.Generator().manual_seed(args.seed + epoch)
            ).tolist()
            ids = order[group * update_size : (group + 1) * update_size]
            model.train()
            optimizer.zero_grad(set_to_none=True)
            sums = dict(loss=0.0, answer_loss=0.0, aux_loss=0.0)
            hits = 0
            started = time.perf_counter()
            for first in range(0, len(ids), args.batch_size):
                part = ids[first : first + args.batch_size]
                batch = [rows[i] for i in part]
                inputs = {
                    k: v.to(device)
                    for k, v in collate_inputs(processor, args.data_dir, batch).items()
                }
                answers = torch.tensor(
                    [class_index(r["target"]["positions"][-1]) for r in batch], device=device
                )
                if args.condition == "B_visual" and args.visual_target == "spatial":
                    out = model(inputs, return_slot_states=True)
                    ans = F.cross_entropy(out["logits"], answers)
                    prediction = model.aux_head(out["slot_states"].float()).reshape(
                        len(part), 4, 36, args.spatial_width
                    )
                    aux = slot_errors(
                        prediction, visual[part].to(device), focus[part].to(device)
                    ).mean()
                    out.update(
                        answer_loss=ans, aux_loss=aux, loss=ans + args.aux_weight * aux
                    )
                else:
                    auxiliary = (
                        visual[part].to(device)
                        if visual is not None
                        else position_targets(batch, device)
                        if args.condition == "C_position"
                        else None
                    )
                    out = model(
                        inputs,
                        answer_index=answers,
                        auxiliary=auxiliary,
                        aux_weight=spec["aux_weight"],
                    )
                weight = len(part) / len(ids)
                (out["loss"] * weight).backward()
                for key in sums:
                    sums[key] += float(out[key].detach()) * weight
                digits = out["logits"].detach().argmax(-1)
                hits += int((digits[:,0]*6 + digits[:,1] == answers).sum())
            norm = torch.nn.utils.clip_grad_norm_(
                params.values(), 1.0, error_if_nonfinite=True
            )
            if args.lr_schedule == "cosine":
                lr = learning_rate_at(update + 1, planned_steps, args.learning_rate,
                                      warmup, args.min_lr)
                for param_group in optimizer.param_groups:
                    param_group["lr"] = lr
            optimizer.step()
            entry = dict(
                step=update + 1,
                epoch=epoch + 1,
                examples=len(ids),
                lr=optimizer.param_groups[0]["lr"],
                **sums,
                teacher_forced_accuracy=hits / len(ids),
                gradient_norm=float(norm),
                seconds=time.perf_counter() - started,
            )
            history.append(entry)
            print(json.dumps(entry), flush=True)
            full_epoch = group + 1 == per_epoch
            if full_epoch:
                predictions, metrics = score_rows(
                    model, processor, args.data_dir, rows, 8, device
                )
                pair = metrics.get("primary_original_and_relevant")
                row = dict(
                    epoch=epoch + 1,
                    updates=update + 1,
                    train_accuracy=metrics["overall"]["accuracy"],
                    train_pairs_correct=pair["correct"] if pair else None,
                    train_pairs_total=pair["total"] if pair else None,
                    prediction_counts=metrics["prediction_counts"],
                )
                if validation:
                    val_predictions, val_metrics = score_rows(
                        model, processor, args.data_dir, validation, args.batch_size, device
                    )
                    row.update(train_loss=answer_loss(predictions),
                               val_loss=answer_loss(val_predictions),
                               val_accuracy=val_metrics["overall"]["accuracy"],
                               val_prediction_counts=val_metrics["prediction_counts"])
                    print(json.dumps(row), flush=True)
                epochs.append(row)
                dump_json(
                    directory / "progress.json",
                    dict(
                        status="training", epochs=epochs, train=metrics, step=update + 1
                    ),
                )
            if (
                full_epoch
                or (update + 1) % args.save_every == 0
                or update + 1 == total_steps
            ):
                save_state(directory, model, optimizer, spec, history, device, epochs)
                if full_epoch and validation and row["val_loss"] < best_loss:
                    save_best(directory, model, spec, row)
                    best_loss = row["val_loss"]
        predictions, metrics = score_rows(
            model, processor, args.data_dir, rows, 8, device
        )
        (directory / "train-predictions.jsonl").write_text(
            "".join(json.dumps(r, allow_nan=False) + "\n" for r in predictions)
        )
        dump_json(directory / "metrics.json", metrics)
        dump_json(
            directory / "progress.json",
            dict(
                status="complete"
                if total_steps == per_epoch * args.epochs
                else "paused",
                epochs=epochs,
                train=metrics,
                step=len(history),
            ),
        )


# Command-line configuration (no generation step)
def parse_args(argv=None):
    """Parse and validate training options; original views are selected by default."""
    parser = argparse.ArgumentParser(
        description="Train A/B/C on an existing fixed dataset; never generates data"
    )
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument(
        "--manifest",
        help="Relative training manifest (default: condition manifest, otherwise train.jsonl)",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--condition", choices=CONDITIONS, default="A_answer")
    # Wall/style extensions are disabled by default during the core A/B/C study.
    parser.add_argument(
        "--variants",
        default="original",
        help="Default: original only. Extensions require e.g. --variants all",
    )
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--revision")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument(
        "--dtype", choices=("auto", "float32", "bfloat16"), default="auto"
    )
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--seed", type=int, default=4776)
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--alpha", type=int, default=16)
    parser.add_argument("--lora-targets", default="q_proj,v_proj")
    parser.add_argument("--learning-rate", "--lr", type=float, default=2e-4)
    parser.add_argument("--lr-schedule", choices=("constant", "cosine"), default="constant")
    parser.add_argument("--warmup-ratio", type=float, default=0.0)
    parser.add_argument("--min-lr", type=float, default=0.0)
    parser.add_argument("--validate-each-epoch", action="store_true",
                        help="Score val.jsonl and save best.pt by lowest validation answer loss")
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--aux-weight", type=float, default=0.1)
    parser.add_argument(
        "--visual-target", choices=("pooled", "spatial"), default="pooled"
    )
    parser.add_argument("--spatial-width", type=int, default=32)
    parser.add_argument("--visual-cache", type=Path)
    parser.add_argument("--frame-batch-size", type=int, default=4)
    parser.add_argument("--save-every", type=int, default=25)
    parser.add_argument("--gradient-checkpointing", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)
    try:
        args.variants = parse_variants(args.variants)
    except ValueError as exc:
        parser.error(str(exc))
    args.lora_targets = [x.strip() for x in args.lora_targets.split(",")]
    if not all(args.lora_targets) or len(set(args.lora_targets)) != len(
        args.lora_targets
    ):
        parser.error("Use distinct nonempty LoRA module names")
    if any(
        x is not None and x < 1
        for x in (
            args.epochs,
            args.max_steps,
            args.limit,
            args.batch_size,
            args.grad_accum,
            args.rank,
            args.alpha,
            args.save_every,
            args.frame_batch_size,
            args.spatial_width,
        )
    ):
        parser.error("Counts must be positive")
    if (
        not all(
            math.isfinite(x)
            for x in (args.learning_rate, args.weight_decay, args.aux_weight)
        )
        or args.learning_rate <= 0
        or min(args.weight_decay, args.aux_weight) < 0
    ):
        parser.error("Invalid optimizer or loss settings")
    if not 0 <= args.warmup_ratio < 1 or not 0 <= args.min_lr <= args.learning_rate:
        parser.error("Require 0 <= warmup ratio < 1 and 0 <= min LR <= learning rate")
    if args.lr_schedule == "constant" and (args.warmup_ratio or args.min_lr):
        parser.error("Warmup and minimum LR require --lr-schedule cosine")
    return args


def main():
    """Dispatch the command-line entry point; importing this module performs no work."""
    train(parse_args())


if __name__ == "__main__":
    main()
