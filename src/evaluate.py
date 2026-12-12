"""Score saved models or run optional development perception probes.

Core: python -m src.evaluate score --checkpoint RUN --data-dir data/train-v2
--manifest val.jsonl --output-dir NEW_DIR. Use test.jsonl only for final scoring.
score_rows shares the training processor/model path and never updates weights.
The diagnose subcommand builds start-position, wall and one-step questions from
extension_set; these probes are separate from the official four-slot task."""

import argparse
import hashlib
import json
import random
from collections import Counter, defaultdict
from importlib import metadata as package_metadata
from pathlib import Path
from tempfile import TemporaryDirectory

from .coords import CELLS
from .dataset import (
    _RULES,
    LETTERS,
    VARIANTS,
    collate_prompts,
    load_records,
    parse_variants,
)


# Optional extension data and perception diagnostics
def load_dev_examples(root, limit_families=None, horizon=4, variants=None):
    """Join extension inputs and targets, keeping only the requested views/horizon."""
    selected = parse_variants(variants)
    expected = set(selected) if selected is not None else set(VARIANTS)
    inputs = load_records(root / "inputs.jsonl")
    targets = load_records(root / "targets.jsonl")
    if inputs.keys() != targets.keys():
        raise ValueError("Development input and answer records do not match")
    families = defaultdict(dict)
    for (family_id, variant), row in inputs.items():
        target = targets[family_id, variant]
        if (
            row["horizon"] != target["horizon"]
            or row["horizon"] not in (1, 4)
            or row["horizon"] != len(row["actions"])
        ):
            raise ValueError(
                f"Inconsistent development horizon for {family_id}/{variant}"
            )
        if row["horizon"] == horizon:
            families[family_id][variant] = row
    if not families:
        raise ValueError(
            f"No {horizon}-step families in the supplied development manifests"
        )
    examples = []
    for family_id in sorted(families)[:limit_families]:
        family = families[family_id]
        if not expected.issubset(family):
            raise ValueError(f"Missing requested variants in family {family_id}")
        base = family["original"]
        for variant, row in family.items():
            if variant not in expected:
                continue
            if row["actions"] != base["actions"] or row["choices"] != base["choices"]:
                raise ValueError(
                    f"Unmatched actions or choices in {family_id}/{variant}"
                )
            index = targets[family_id, variant]["answer_index"]
            if type(index) is not int or not 0 <= index < 4:
                raise ValueError(f"Invalid answer in {family_id}/{variant}")
            model_input = {
                field: row[field] for field in ("image", "actions", "choices")
            }
            examples.append(
                ({"family_id": family_id, "input": model_input}, variant, index)
            )
        if "original" in expected:
            answer = targets[family_id, "original"]["answer_index"]
            if (
                "relevant" in expected
                and targets[family_id, "relevant"]["answer_index"] == answer
                or any(
                    targets[family_id, v]["answer_index"] != answer
                    for v in ("irrelevant", "appearance")
                    if v in expected
                )
            ):
                raise ValueError(f"Unexpected control answers in {family_id}")
    return examples


def render_labeled_views(dataset, destination, views):
    """Write optional coordinate-labeled copies for legacy diagnostic workflows."""
    from .data_tool.grid import render_grid

    targets = load_records(dataset / "targets.jsonl")
    cell_size = json.loads((dataset / "metadata.json").read_text())["cell_size"]
    for family, variant, name in sorted(set(views)):
        path = destination / name
        if Path(name).is_absolute() or not path.resolve().is_relative_to(
            destination.resolve()
        ):
            raise ValueError("Image path outside output directory")
        target = targets[family, variant]
        style = "appearance" if variant == "appearance" else "original"
        path.parent.mkdir(parents=True, exist_ok=True)
        render_grid(
            target["walls"], target["start"], style, cell_size, axis_labels=True
        ).save(path)


TASKS = ("start_position", "wall_identification", "one_step")


def build_cases(root, families=30, seed=4776, horizon=1, variant="original"):
    """Create reproducible four-choice probes; target state stays outside prompts."""
    from .data_tool.grid import simulate

    root = Path(root)
    inputs, targets = (
        load_records(root / name) for name in ("inputs.jsonl", "targets.jsonl")
    )
    if inputs.keys() != targets.keys():
        raise ValueError("Input and target records differ")
    keys = sorted(
        k for k, row in inputs.items() if row["horizon"] == horizon and k[1] == variant
    )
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
        if (
            len(inp["actions"]) != horizon
            or target["horizon"] != horizon
            or path != tuple(map(tuple, target["positions"]))
            or tuple(inp["choices"][target["answer_index"]]) != path[-1]
        ):
            raise ValueError(f"Invalid trajectory or answer: {key}")
        if not walls or len(CELLS) - len(walls) < 3:
            raise ValueError(f"Cannot construct wall probe: {key}")
        probes = [("start_position", None), ("wall_identification", None)]
        probes.extend(
            ("one_step", action) for action in ("up", "down", "left", "right")
        )
        for t, (task, action) in enumerate(probes):
            answer = (i + t) % 4
            if task == "wall_identification":
                gold = rng.choice(sorted(walls))
                candidates = rng.sample([c for c in CELLS if c not in walls], 3)
                question = "Which one of these four cells contains a wall?"
            else:
                gold = (
                    start
                    if task == "start_position"
                    else simulate(start, [action], walls)[0]
                )
                candidates = rng.sample([c for c in CELLS if c != gold], 3)
                question = (
                    "Which cell contains the agent in the initial image?"
                    if task == "start_position"
                    else f"Execute exactly one move: {action}. Where does the agent finish?"
                )
            transition = None
            if task == "one_step":
                dr, dc = {
                    "up": (-1, 0),
                    "down": (1, 0),
                    "left": (0, -1),
                    "right": (0, 1),
                }[action]
                attempted = start[0] + dr, start[1] + dc
                transition = (
                    "boundary"
                    if not all(1 <= x <= 6 for x in attempted)
                    else "wall"
                    if attempted in walls
                    else "move"
                )
            candidates.insert(answer, gold)
            cases.append(
                dict(
                    case_id=f"{key[0]}/{variant}/{task}"
                    + (f"/{action}" if action else ""),
                    family_id=key[0],
                    variant=variant,
                    task=task,
                    action=action,
                    image=inp["image"],
                    question=question,
                    choices=[list(c) for c in candidates],
                    answer_index=answer,
                    transition=transition if task == "one_step" else None,
                )
            )
    return cases


def render_diagnostic_prompt(processor, case):
    # No learned slots: both the original and adapted model receive exactly the
    # same diagnostic prompt. These are probes, not official four-step scores.
    """Render a no-slot perception/one-step question without exposing its answer."""
    text = [_RULES, case["question"]]
    text.extend(
        f"{a}. ({r}, {c})" for a, (r, c) in zip(LETTERS, case["choices"], strict=True)
    )
    text.append("Answer with one letter.")
    return processor.apply_chat_template(
        [
            {
                "role": "user",
                "content": [
                    {"type": "image"},
                    {"type": "text", "text": "\n".join(text)},
                ],
            }
        ],
        tokenize=False,
        add_generation_prompt=True,
    )


def summarize_diagnostics(records):
    """Aggregate probe accuracy by task and movement/obstacle category."""
    if not records:
        raise ValueError("No predictions")

    def metric(rows):
        labels = Counter(r["answer_index"] for r in rows)
        correct = sum(r["correct"] for r in rows)
        return dict(
            correct=correct,
            total=len(rows),
            accuracy=correct / len(rows),
            invalid=sum(r["prediction_index"] is None for r in rows),
            answer_counts={LETTERS[k]: labels[k] for k in range(4)},
            majority_letter_accuracy=max(labels.values()) / len(rows),
        )

    groups = defaultdict(list)
    transitions = defaultdict(list)
    for row in records:
        groups[row["task"]].append(row)
        if row["task"] == "one_step":
            transitions[row["transition"]].append(row)
    return dict(
        by_task={k: metric(v) for k, v in sorted(groups.items())},
        one_step_by_transition={k: metric(v) for k, v in sorted(transitions.items())},
    )


def evaluate_cases(model, processor, root, cases, batch_size, device):
    """Run batched no-gradient inference on explicit diagnostic questions."""
    import torch

    records = []
    model.eval()
    with torch.inference_mode():
        for first in range(0, len(cases), batch_size):
            batch = cases[first : first + batch_size]
            packed = collate_prompts(
                processor,
                root,
                [c["image"] for c in batch],
                [render_diagnostic_prompt(processor, c) for c in batch],
            )
            logits = (
                model({k: v.to(device) for k, v in packed.items()})["logits"]
                .float()
                .cpu()
            )
            if tuple(logits.shape) != (len(batch), 4):
                raise ValueError("Expected four candidate logits")
            for case, scores in zip(batch, logits, strict=True):
                valid = bool(torch.isfinite(scores).all())
                pred = int(scores.argmax()) if valid else None
                records.append(
                    dict(
                        case,
                        prediction_index=pred,
                        correct=pred == case["answer_index"],
                        prediction_cell=case["choices"][pred]
                        if pred is not None
                        else None,
                        choice_logits=scores.tolist() if valid else None,
                    )
                )
    return records


def data_signature(root, cases, image_root=None):
    """Fingerprint the selected probe inputs and image bytes for comparisons."""
    digest = hashlib.sha256(json.dumps(cases, sort_keys=True).encode())
    for name in ["inputs.jsonl", "targets.jsonl", *sorted({c["image"] for c in cases})]:
        path = Path(name)
        base = (
            root if name in ("inputs.jsonl", "targets.jsonl") else (image_root or root)
        )
        resolved = (base / path).resolve()
        if path.is_absolute() or not resolved.is_relative_to(base.resolve()):
            raise ValueError("Diagnostic image outside dataset")
        digest.update(
            name.encode() + b"\0" + hashlib.sha256(resolved.read_bytes()).digest()
        )
    return digest.hexdigest()


def diagnose_main(argv=None):
    """Parse the diagnostic CLI and export questions or evaluate a model."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    source = parser.add_mutually_exclusive_group()
    source.add_argument(
        "--base",
        action="store_true",
        help="Unadapted pretrained model; LoRA starts at zero",
    )
    source.add_argument(
        "--run-dir", type=Path, help="Round-one A directory containing last.pt"
    )
    source.add_argument("--paired-checkpoint", type=Path, help="Paired A weights.pt")
    parser.add_argument("--model", default="Qwen/Qwen2.5-VL-3B-Instruct")
    parser.add_argument("--revision")
    parser.add_argument("--axis-labels", action="store_true")
    parser.add_argument(
        "--prepare-only",
        action="store_true",
        help="Write labeled probes without loading torch or a model",
    )
    parser.add_argument("--families", type=int, default=30)
    parser.add_argument("--seed", type=int, default=4776)
    parser.add_argument("--horizon", type=int, choices=(1, 4), default=1)
    parser.add_argument(
        "--variant",
        choices=("original", "relevant", "irrelevant", "appearance"),
        default="original",
    )
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument(
        "--dtype", choices=("auto", "float32", "bfloat16"), default="auto"
    )
    args = parser.parse_args(argv)
    if args.output_dir.exists() or args.families < 1 or args.batch_size < 1:
        parser.error("Use a new output directory and positive counts")
    if not args.prepare_only and not (
        args.base or args.run_dir or args.paired_checkpoint
    ):
        parser.error("Select --base, --run-dir, or --paired-checkpoint")
    cases = build_cases(
        args.data_dir, args.families, args.seed, args.horizon, args.variant
    )
    metadata = dict(
        seed=args.seed,
        families=args.families,
        horizon=args.horizon,
        variant=args.variant,
        prompt_format="four-choice diagnostic without slots",
        scope="Development-only diagnostic; not an official A/B/C score",
        prepared_only=args.prepare_only,
    )
    records = None
    if not args.prepare_only:
        import torch

        from .train import (
            build_model,
            checkpoint_path,
            file_hash,
            identify_base,
            load_for_inference,
            resolve_device,
        )

        device = resolve_device(args.device)
        if args.base:
            dtype = (
                args.dtype
                if args.dtype != "auto"
                else (
                    "bfloat16"
                    if device.type == "cuda" and torch.cuda.is_bf16_supported()
                    else "float32"
                )
            )
            if dtype == "bfloat16" and (
                device.type != "cuda" or not torch.cuda.is_bf16_supported()
            ):
                parser.error("bfloat16 requires a compatible CUDA device")
            spec = dict(
                base=identify_base(args.model, args.revision),
                condition="A_answer",
                seed=args.seed,
                rank=8,
                alpha=16,
                dtype=dtype,
                gradient_checkpointing=False,
            )
            model, processor = build_model(spec, device)
            metadata.update(source="pretrained", spec=spec)
        elif args.run_dir:
            model, processor = load_for_inference(args.run_dir, device)
            metadata.update(
                source="round1",
                checkpoint_sha256=file_hash(checkpoint_path(args.run_dir)),
            )
        else:
            from .train import load_for_inference

            model, processor = load_for_inference(args.paired_checkpoint, device)
            metadata.update(
                source="paired", checkpoint_sha256=file_hash(args.paired_checkpoint)
            )
        if model.condition != "A_answer":
            raise ValueError(
                "This diagnostic compares the pretrained model with A checkpoints only"
            )
        metadata.update(
            device=str(device),
            scoring="argmax of the four answer-letter logits",
            versions={
                name: package_metadata.version(name)
                for name in ("torch", "transformers", "peft", "pillow")
            },
        )
    args.output_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output_dir.parent) as tmp:
        out = Path(tmp) / "diagnostics"
        out.mkdir()
        image_root = args.data_dir
        if args.axis_labels:
            image_root = out
            render_labeled_views(
                args.data_dir,
                out,
                ((c["family_id"], c["variant"], c["image"]) for c in cases),
            )
        metadata["data_sha256"] = data_signature(args.data_dir, cases, image_root)
        if args.axis_labels:
            metadata["axis_labels"] = True
        if not args.prepare_only:
            records = evaluate_cases(
                model, processor, image_root, cases, args.batch_size, device
            )

        def write_rows(name, rows):
            (out / name).write_text(
                "".join(json.dumps(r, allow_nan=False) + "\n" for r in rows)
            )

        write_rows("cases.jsonl", cases)
        (out / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
        if records is not None:
            write_rows("predictions.jsonl", records)
            (out / "metrics.json").write_text(
                json.dumps(summarize_diagnostics(records), indent=2) + "\n"
            )
        out.rename(args.output_dir)
    print(f"Wrote {len(cases)} development probes to {args.output_dir}")


# Core fixed-manifest scoring
def summarize_predictions(records):
    """Summarize accuracy, invalid answers, letter counts and optional paired scores."""
    if not records:
        raise ValueError("No predictions")

    def accuracy(rows):
        hits = sum(r["correct"] for r in rows)
        return dict(correct=hits, total=len(rows), accuracy=hits / len(rows))

    grouping = defaultdict(dict)
    for r in records:
        f = grouping[r["family_id"]]
        if r["variant"] in f:
            raise ValueError("Duplicate family/variant prediction")
        f[r["variant"]] = r
    variants = set(next(iter(grouping.values())))
    if any(set(f) != variants for f in grouping.values()):
        raise ValueError("Incomplete evaluation families")
    metrics = dict(
        views=len(records),
        families=len(grouping),
        overall=accuracy(records),
        accuracy_by_variant={
            v: accuracy([f[v] for f in grouping.values()]) for v in sorted(variants)
        },
        nonfinite_candidate_rows=sum(r["prediction_index"] is None for r in records),
        prediction_counts={
            a: sum(r["prediction_index"] == i for r in records)
            for i, a in enumerate(LETTERS)
        },
        changes_from_original={},
    )
    for v in sorted(variants - {"original"}):
        if "original" not in variants:
            continue
        pairs = list(grouping.values())
        key = "original_and_" + v
        joint = sum(f["original"]["correct"] and f[v]["correct"] for f in pairs)
        metrics[key] = dict(
            correct=joint, total=len(pairs), accuracy=joint / len(pairs)
        )
        metrics["changes_from_original"][v] = dict(
            prediction_changed=sum(
                f["original"]["prediction_index"] != f[v]["prediction_index"]
                for f in pairs
            ),
            corrected=sum(
                not f["original"]["correct"] and f[v]["correct"] for f in pairs
            ),
            newly_broken=sum(
                f["original"]["correct"] and not f[v]["correct"] for f in pairs
            ),
        )
    if "original_and_relevant" in metrics:
        metrics["primary_original_and_relevant"] = metrics["original_and_relevant"]
    return metrics


def score_rows(model, processor, root, rows, batch_size, device):
    """Return per-example predictions and summary metrics without updating weights."""
    import torch

    from .dataset import collate_inputs

    model.eval()
    records = []
    with torch.inference_mode():
        for begin in range(0, len(rows), batch_size):
            batch = rows[begin : begin + batch_size]
            packed = collate_inputs(processor, root, batch)
            logits = (
                model({k: v.to(device) for k, v in packed.items()})["logits"]
                .float()
                .cpu()
            )
            if tuple(logits.shape) != (len(batch), 4):
                raise ValueError("Expected four answer scores")
            for row, scores in zip(batch, logits, strict=True):
                valid = bool(torch.isfinite(scores).all())
                pred = int(scores.argmax()) if valid else None
                records.append(
                    dict(
                        family_id=row["family_id"],
                        variant=row.get("variant", "original"),
                        horizon=len(row["input"]["actions"]),
                        answer_index=row["target"]["answer_index"],
                        prediction_index=pred,
                        correct=pred == row["target"]["answer_index"],
                        choice_logits=scores.tolist() if valid else None,
                    )
                )
    return records, summarize_predictions(records)


# Command-line scoring entry point
def score_main(argv):
    """Load a saved model and score the requested fixed manifest or extension views."""
    from .dataset import load_training_rows
    from .train import load_for_inference, resolve_device

    parser = argparse.ArgumentParser(
        description="Score a checkpoint against a fixed manifest or official development set"
    )
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument(
        "--variants",
        default="original",
        help="Default: original only; all enables optional robustness views",
    )
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument(
        "--manifest",
        help="Relative manifest, e.g. hold.jsonl; omitted for official inputs/targets",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--image-root", type=Path, help="Optional rerendered official image root"
    )
    parser.add_argument("--horizon", type=int, choices=(1, 4), default=4)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--batch-size", type=int, default=1)
    args = parser.parse_args(argv)
    try:
        args.variants = parse_variants(args.variants)
    except ValueError as exc:
        parser.error(str(exc))
    if args.output_dir.exists() or args.batch_size < 1:
        parser.error("Use a new output directory and positive batch size")
    if args.manifest:
        rows = load_training_rows(
            args.data_dir, "A_answer", manifest=args.manifest, variants=args.variants
        )
    else:
        examples = load_dev_examples(
            args.data_dir, horizon=args.horizon, variants=args.variants
        )
        rows = [
            dict(
                family_id=r["family_id"],
                variant=v,
                input=r["input"],
                target={"answer_index": a},
            )
            for r, v, a in examples
        ]
    device = resolve_device(args.device)
    model, proc = load_for_inference(args.checkpoint, device)
    predictions, metrics = score_rows(
        model, proc, args.image_root or args.data_dir, rows, args.batch_size, device
    )
    metrics["variants"] = args.variants if args.variants is not None else "all"
    args.output_dir.mkdir(parents=True)
    (args.output_dir / "predictions.jsonl").write_text(
        "".join(json.dumps(r, allow_nan=False) + "\n" for r in predictions)
    )
    (args.output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps(metrics["overall"]))


def main(argv=None):
    """Dispatch the command-line entry point; importing this module performs no work."""
    import sys

    values = list(sys.argv[1:] if argv is None else argv)
    if values and values[0] == "score":
        return score_main(values[1:])
    if values and values[0] == "diagnose":
        return diagnose_main(values[1:])
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("score", "diagnose"))
    parser.parse_args(values)


if __name__ == "__main__":
    main()
