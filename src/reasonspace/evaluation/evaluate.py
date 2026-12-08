"""Score a training checkpoint on matched development families at a single horizon."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import torch

from src.data.validate import VARIANTS, load_records


def load_dev_examples(root, limit_families=None, horizon=4):
    inputs = load_records(root / "inputs.jsonl")
    targets = load_records(root / "targets.jsonl")
    if inputs.keys() != targets.keys():
        raise ValueError("Development input and answer records do not match")
    families = defaultdict(dict)
    for (family_id, variant), row in inputs.items():
        target = targets[family_id, variant]
        if (row["horizon"] != target["horizon"] or row["horizon"] not in (1, 4)
                or row["horizon"] != len(row["actions"])):
            raise ValueError(f"Inconsistent development horizon for {family_id}/{variant}")
        if row["horizon"] == horizon:
            families[family_id][variant] = row
    if not families:
        raise ValueError(f"No {horizon}-step families in the supplied development manifests")
    examples = []
    for family_id in sorted(families)[:limit_families]:
        family = families[family_id]
        if family.keys() != VARIANTS:
            raise ValueError(f"Incomplete four-variant family {family_id}")
        base = family["original"]
        for variant, row in family.items():
            if row["actions"] != base["actions"] or row["choices"] != base["choices"]:
                raise ValueError(f"Unmatched actions or choices in {family_id}/{variant}")
            index = targets[family_id, variant]["answer_index"]
            if type(index) is not int or not 0 <= index < 4:
                raise ValueError(f"Invalid answer in {family_id}/{variant}")
            model_input = {field: row[field] for field in ("image", "actions", "choices")}
            examples.append(({"family_id": family_id, "input": model_input}, variant, index))
        answer = targets[family_id, "original"]["answer_index"]
        if (targets[family_id, "relevant"]["answer_index"] == answer
                or any(targets[family_id, v]["answer_index"] != answer
                       for v in ("irrelevant", "appearance"))):
            raise ValueError(f"Unexpected control answers in {family_id}")
    return examples


def accuracy(flags):
    correct = sum(flags)
    return {"correct": correct, "total": len(flags), "accuracy": correct / len(flags)}


@torch.inference_mode()
def evaluate(model, processor, data_dir, examples, batch_size, device):
    from ..training.dataset import collate_inputs

    model.eval()
    results = []
    family_correct = defaultdict(dict)
    for begin in range(0, len(examples), batch_size):
        batch = examples[begin:begin + batch_size]
        model_rows = [row["input"] for row, _, _ in batch]
        tokens = collate_inputs(processor, data_dir, model_rows)
        inputs = {key: value.to(device) for key, value in tokens.items()}
        logits = model(inputs)["logits"].float().cpu()
        if tuple(logits.shape) != (len(batch), 4):
            raise ValueError(f"Expected four answer logits per example, got {logits.shape}")
        for (row, variant, answer), scores in zip(batch, logits, strict=True):
            valid = bool(torch.isfinite(scores).all())
            prediction = int(scores.argmax()) if valid else None
            correct = prediction == answer
            family_correct[row["family_id"]][variant] = correct
            results.append({
                "family_id": row["family_id"], "variant": variant,
                "horizon": len(row["input"]["actions"]),
                "answer_index": answer, "prediction_index": prediction, "correct": correct,
                "choice_logits": scores.tolist() if valid else None,
            })

    families = list(family_correct.values())
    per_variant = {v: accuracy([family[v] for family in families]) for v in sorted(VARIANTS)}
    joint = {v: accuracy([family["original"] and family[v] for family in families])
             for v in ("relevant", "irrelevant", "appearance")}
    changes = {
        variant: {
            "corrected": sum(not family["original"] and family[variant] for family in families),
            "newly_broken": sum(family["original"] and not family[variant] for family in families),
        }
        for variant in joint
    }
    metrics = {
        "horizon": len(examples[0][0]["input"]["actions"]),
        "families": len(families), "views": len(results),
        "scoring": "highest of four candidate logits at the answer cue",
        "nonfinite_candidate_rows": sum(r["prediction_index"] is None for r in results),
        "accuracy_by_variant": per_variant,
        "original_and_relevant": joint["relevant"],
        "original_and_irrelevant": joint["irrelevant"],
        "original_and_appearance": joint["appearance"],
        "changes_from_original": changes,
        "original_minus_appearance_accuracy": (
            per_variant["original"]["accuracy"] - per_variant["appearance"]["accuracy"]),
    }
    if metrics["horizon"] == 4:
        metrics["primary_original_and_relevant"] = joint["relevant"]
    return results, metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True,
                        help="Development dataset containing inputs.jsonl and targets.jsonl")
    parser.add_argument("--output-dir", type=Path, required=True, help="New result directory")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--horizon", type=int, choices=(1, 4), default=4,
                        help="Four steps for the primary comparison, one step for the control")
    parser.add_argument("--limit-families", type=int, help="Evaluate the first N complete families")
    parser.add_argument("--device", choices=("cpu", "cuda"),
                        default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if args.batch_size < 1 or (args.limit_families is not None and args.limit_families < 1):
        parser.error("Batch size and family limit must be positive")
    if args.output_dir.exists():
        parser.error(f"Output already exists: {args.output_dir}")
    examples = load_dev_examples(args.data_dir, args.limit_families, args.horizon)
    from ..training.train import load_for_inference

    device = torch.device(args.device)
    model, processor = load_for_inference(args.run_dir, device)
    started = perf_counter()
    predictions, metrics = evaluate(model, processor, args.data_dir, examples, args.batch_size, device)
    metrics["inference_seconds"] = perf_counter() - started
    metrics["run_dir"] = str(args.run_dir)
    metrics["condition"] = model.condition
    args.output_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output_dir.parent) as temp:
        root = Path(temp) / "results"
        root.mkdir()
        with (root / "predictions.jsonl").open("w", encoding="utf-8") as stream:
            for row in predictions:
                stream.write(json.dumps(row, allow_nan=False) + "\n")
        (root / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
        root.rename(args.output_dir)
    matched = metrics["original_and_relevant"]
    print(f"{args.horizon}-step original and relevant both correct: "
          f"{matched['correct']}/{matched['total']} ({matched['accuracy']:.1%}). "
          f"Wrote {args.output_dir}")


if __name__ == "__main__":
    main()
