"""Separate initial-state perception from one-step execution on development maps."""
import argparse
from collections import Counter, defaultdict
import hashlib
from importlib import metadata as package_metadata
import json
from pathlib import Path
import random
from tempfile import TemporaryDirectory

from src.data.grid import CELLS, simulate
from src.data.render_views import render_labeled_views
from src.data.validate import load_records
from ..training.dataset import LETTERS, _RULES, collate_prompts


TASKS = ("start_position", "wall_identification", "one_step")


def build_cases(root, families=30, seed=4776, horizon=1, variant="original"):
    """Create reproducible four-choice probes; target state stays outside prompts."""
    root = Path(root)
    inputs, targets = (load_records(root / name) for name in ("inputs.jsonl", "targets.jsonl"))
    if inputs.keys() != targets.keys():
        raise ValueError("Input and target records differ")
    keys = sorted(k for k, row in inputs.items() if row["horizon"] == horizon and k[1] == variant)
    if families < 1 or families > len(keys):
        raise ValueError(f"Requested {families} families; {len(keys)} are available")
    rng = random.Random(seed)
    rng.shuffle(keys)
    cases = []
    for i, key in enumerate(keys[:families]):
        inp, target = inputs[key], targets[key]
        start = tuple(target["start"])
        walls = set(map(tuple, target["walls"]))
        path = simulate(start, inp["actions"], walls)
        if (len(inp["actions"]) != horizon or target["horizon"] != horizon
                or path != tuple(map(tuple, target["positions"]))
                or tuple(inp["choices"][target["answer_index"]]) != path[-1]):
            raise ValueError(f"Invalid trajectory or answer: {key}")
        if not walls or len(CELLS) - len(walls) < 3:
            raise ValueError(f"Cannot construct wall probe: {key}")
        probes = [("start_position", None), ("wall_identification", None)]
        probes.extend(("one_step", action) for action in ("up", "down", "left", "right"))
        for t, (task, action) in enumerate(probes):
            answer = (i + t) % 4
            if task == "wall_identification":
                gold = rng.choice(sorted(walls))
                candidates = rng.sample([c for c in CELLS if c not in walls], 3)
                question = "Which one of these four cells contains a wall?"
            else:
                gold = start if task == "start_position" else simulate(start, [action], walls)[0]
                candidates = rng.sample([c for c in CELLS if c != gold], 3)
                question = ("Which cell contains the agent in the initial image?" if task == "start_position"
                            else f"Execute exactly one move: {action}. Where does the agent finish?")
            transition = None
            if task == "one_step":
                dr, dc = {"up": (-1, 0), "down": (1, 0), "left": (0, -1), "right": (0, 1)}[action]
                attempted = start[0] + dr, start[1] + dc
                transition = ("boundary" if not all(1 <= x <= 6 for x in attempted)
                              else "wall" if attempted in walls else "move")
            candidates.insert(answer, gold)
            cases.append(dict(case_id=f"{key[0]}/{variant}/{task}" + (f"/{action}" if action else ""), family_id=key[0], variant=variant,
                              task=task, action=action, image=inp["image"], question=question,
                              choices=[list(c) for c in candidates], answer_index=answer,
                              transition=transition if task == "one_step" else None))
    return cases


def render_prompt(processor, case):
    # No learned slots: both the original and adapted model receive exactly the
    # same diagnostic prompt. These are probes, not official four-step scores.
    text = [_RULES, case["question"]]
    text.extend(f"{a}. ({r}, {c})" for a, (r, c) in zip(LETTERS, case["choices"], strict=True))
    text.append("Answer with one letter.")
    return processor.apply_chat_template([{"role": "user", "content": [
        {"type": "image"}, {"type": "text", "text": "\n".join(text)}
    ]}], tokenize=False, add_generation_prompt=True)


def summarize(records):
    if not records:
        raise ValueError("No predictions")
    def metric(rows):
        labels = Counter(r["answer_index"] for r in rows)
        correct = sum(r["correct"] for r in rows)
        return dict(correct=correct, total=len(rows), accuracy=correct / len(rows),
                    invalid=sum(r["prediction_index"] is None for r in rows),
                    answer_counts={LETTERS[k]: labels[k] for k in range(4)},
                    majority_letter_accuracy=max(labels.values()) / len(rows))
    groups = defaultdict(list)
    transitions = defaultdict(list)
    for row in records:
        groups[row["task"]].append(row)
        if row["task"] == "one_step":
            transitions[row["transition"]].append(row)
    return dict(by_task={k: metric(v) for k, v in sorted(groups.items())},
                one_step_by_transition={k: metric(v) for k, v in sorted(transitions.items())})


def evaluate_cases(model, processor, root, cases, batch_size, device):
    import torch
    records = []
    model.eval()
    with torch.inference_mode():
        for first in range(0, len(cases), batch_size):
            batch = cases[first:first + batch_size]
            packed = collate_prompts(processor, root, [c["image"] for c in batch],
                                     [render_prompt(processor, c) for c in batch])
            logits = model({k: v.to(device) for k, v in packed.items()})["logits"].float().cpu()
            if tuple(logits.shape) != (len(batch), 4):
                raise ValueError("Expected four candidate logits")
            for case, scores in zip(batch, logits, strict=True):
                valid = bool(torch.isfinite(scores).all())
                pred = int(scores.argmax()) if valid else None
                records.append(dict(case, prediction_index=pred, correct=pred == case["answer_index"],
                                    prediction_cell=case["choices"][pred] if pred is not None else None,
                                    choice_logits=scores.tolist() if valid else None))
    return records


def data_signature(root, cases, image_root=None):
    digest = hashlib.sha256(json.dumps(cases, sort_keys=True).encode())
    for name in ["inputs.jsonl", "targets.jsonl", *sorted({c["image"] for c in cases})]:
        path = Path(name)
        base = root if name in ("inputs.jsonl", "targets.jsonl") else (image_root or root)
        resolved = (base / path).resolve()
        if path.is_absolute() or not resolved.is_relative_to(base.resolve()):
            raise ValueError("Diagnostic image outside dataset")
        digest.update(name.encode() + b"\0" + hashlib.sha256(resolved.read_bytes()).digest())
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--base", action="store_true", help="Unadapted pretrained model; LoRA starts at zero")
    source.add_argument("--run-dir", type=Path, help="Round-one A directory containing last.pt")
    source.add_argument("--paired-checkpoint", type=Path, help="Paired A weights.pt")
    parser.add_argument("--model", default="Qwen/Qwen2.5-VL-3B-Instruct")
    parser.add_argument("--revision")
    parser.add_argument("--axis-labels", action="store_true")
    parser.add_argument("--prepare-only", action="store_true", help="Write labeled probes without loading torch or a model")
    parser.add_argument("--families", type=int, default=30)
    parser.add_argument("--seed", type=int, default=4776)
    parser.add_argument("--horizon", type=int, choices=(1, 4), default=1)
    parser.add_argument("--variant", choices=("original", "relevant", "irrelevant", "appearance"), default="original")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--dtype", choices=("auto", "float32", "bfloat16"), default="auto")
    args = parser.parse_args()
    if args.output_dir.exists() or args.families < 1 or args.batch_size < 1:
        parser.error("Use a new output directory and positive counts")
    if not args.prepare_only and not (args.base or args.run_dir or args.paired_checkpoint):
        parser.error("Select --base, --run-dir, or --paired-checkpoint")
    cases = build_cases(args.data_dir, args.families, args.seed, args.horizon, args.variant)
    metadata = dict(seed=args.seed, families=args.families, horizon=args.horizon, variant=args.variant,
                    prompt_format="four-choice diagnostic without slots",
                    scope="Development-only diagnostic; not an official A/B/C score", prepared_only=args.prepare_only)
    records = None
    if not args.prepare_only:
        import torch
        from ..training.train import (build_model, file_hash, identify_base, load_for_inference, resolve_device)
        device = resolve_device(args.device)
        if args.base:
            dtype = args.dtype if args.dtype != "auto" else ("bfloat16" if device.type == "cuda" and torch.cuda.is_bf16_supported() else "float32")
            if dtype == "bfloat16" and (device.type != "cuda" or not torch.cuda.is_bf16_supported()):
                parser.error("bfloat16 requires a compatible CUDA device")
            spec = dict(base=identify_base(args.model, args.revision), condition="A_answer", seed=args.seed,
                        rank=8, alpha=16, dtype=dtype, gradient_checkpointing=False)
            model, processor = build_model(spec, device)
            metadata.update(source="pretrained", spec=spec)
        elif args.run_dir:
            model, processor = load_for_inference(args.run_dir, device)
            metadata.update(source="round1", checkpoint_sha256=file_hash(args.run_dir / "last.pt"))
        else:
            from ..paired.v2_pilot import load_checkpoint
            model, processor, _ = load_checkpoint(args.paired_checkpoint, device)
            metadata.update(source="paired", checkpoint_sha256=file_hash(args.paired_checkpoint))
        if model.condition != "A_answer":
            raise ValueError("This diagnostic compares the pretrained model with A checkpoints only")
        metadata.update(device=str(device), scoring="argmax of the four answer-letter logits",
                        versions={name: package_metadata.version(name) for name in ("torch", "transformers", "peft", "pillow")})
    args.output_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output_dir.parent) as tmp:
        out = Path(tmp) / "diagnostics"
        out.mkdir()
        image_root = args.data_dir
        if args.axis_labels:
            image_root = out
            render_labeled_views(args.data_dir, out, ((c["family_id"], c["variant"], c["image"]) for c in cases))
        metadata["data_sha256"] = data_signature(args.data_dir, cases, image_root)
        if args.axis_labels:
            metadata["axis_labels"] = True
        if not args.prepare_only:
            records = evaluate_cases(model, processor, image_root, cases, args.batch_size, device)
        def write_rows(name, rows):
            (out / name).write_text("".join(json.dumps(r, allow_nan=False) + "\n" for r in rows))
        write_rows("cases.jsonl", cases)
        (out / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
        if records is not None:
            write_rows("predictions.jsonl", records)
            (out / "metrics.json").write_text(json.dumps(summarize(records), indent=2) + "\n")
        out.rename(args.output_dir)
    print(f"Wrote {len(cases)} development probes to {args.output_dir}")


if __name__ == "__main__":
    main()
