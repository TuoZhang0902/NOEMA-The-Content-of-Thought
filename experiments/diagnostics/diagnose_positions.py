"""Compare C's four position predictions with its greedy coordinate answer.

Run from the repository root with --bundle pointing to the extracted NOEMA-3
source plus results. Only the release's patched src supports digit decoding.
No training or test-set selection is performed.
"""

import argparse
import json
import sys
from pathlib import Path


def summarize(records):
    """Count maps, not tokens, in the two endpoint comparisons."""
    def rate(flags):
        flags = list(flags)
        return dict(correct=sum(flags), total=len(flags),
                    accuracy=sum(flags) / len(flags) if flags else None)

    def cross(flags):
        counts = dict(both_correct=0, head_only=0, answer_only=0, neither=0)
        for head, final in zip(flags, answers, strict=True):
            key = ("both_correct" if final else "head_only") if head else (
                "answer_only" if final else "neither")
            counts[key] += 1
        return counts

    if not records:
        raise ValueError("No validation records")
    steps = [[a == b for a, b in zip(r["positions"], r["gold"], strict=True)]
             for r in records]
    answers = [r["answer"] == r["gold"][-1] for r in records]
    return dict(
        per_step=[rate(s[i] for s in steps) for i in range(4)],
        all_positions=rate(f for s in steps for f in s),
        all_four=rate(all(s) for s in steps),
        final_answer=rate(answers),
        fourth_step_vs_answer=cross(s[-1] for s in steps),
        all_four_vs_answer=cross(all(s) for s in steps),
        same_endpoint_count=sum(r["positions"][-1] == r["answer"] for r in records),
        by_move={kind: rate(ok for row, flags in zip(records, steps, strict=True)
                            for event, ok in zip(row["events"], flags, strict=True)
                            if event == kind) for kind in ("move", "wall", "boundary")},
    )


def events(row):
    """Classify each attempted move using simulator labels only after inference."""
    deltas = {"up": (-1, 0), "down": (1, 0), "left": (0, -1), "right": (0, 1)}
    pos = tuple(row["state"]["start"])
    walls = set(map(tuple, row["state"]["walls"]))
    kinds = []
    for action, gold in zip(row["input"]["actions"], row["target"]["positions"], strict=True):
        dr, dc = deltas[action]
        candidate = (pos[0] + dr, pos[1] + dc)
        if not all(1 <= x <= 6 for x in candidate):
            kinds.append("boundary")
        elif candidate in walls:
            kinds.append("wall")
        else:
            kinds.append("move")
            pos = candidate
        if pos != tuple(gold):
            raise ValueError(f"Trajectory mismatch for {row['family_id']}")
    return kinds


def predict(model, processor, data, rows, batch_size, device):
    """Read slot states before decoding. Predict the column using the predicted row."""
    import torch
    from src.coords import CELLS
    from src.dataset import collate_inputs

    records = []
    model.eval()
    with torch.inference_mode():
        for start in range(0, len(rows), batch_size):
            batch = rows[start:start + batch_size]
            inputs = {k: v.to(device) for k, v in collate_inputs(processor, data, batch).items()}
            out = model(inputs, return_slot_states=True)
            positions = model.aux_head(out["slot_states"].to(model.aux_head.weight.dtype))
            first = out["logits"].argmax(-1)
            second = model(model.append_row(inputs, first))["logits"]
            if (positions.shape != (len(batch), 4, 36) or
                    out["logits"].shape != second.shape or second.shape != (len(batch), 6)):
                raise ValueError("Expected four 36-cell predictions and two six-way digits")
            if not all(torch.isfinite(x).all() for x in (positions, out["logits"], second)):
                raise ValueError("Non-finite logits")
            finals = (first * 6 + second.argmax(-1)).tolist()
            for row, ids, final in zip(batch, positions.argmax(-1).tolist(), finals, strict=True):
                records.append(dict(family_id=row["family_id"], variant=row["variant"],
                                    gold=row["target"]["positions"], events=events(row),
                                    positions=[list(CELLS[i]) for i in ids],
                                    answer=list(CELLS[final])))
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, default=Path("data/train-v2"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/coordinate-C-positions"))
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--check-only", action="store_true", help="Verify inputs without loading Qwen")
    args = parser.parse_args()
    bundle = args.bundle.resolve()
    checkpoint = bundle / "runs/C/best.pt"
    if not (bundle / "src/train.py").is_file() or not checkpoint.is_file():
        parser.error("Extract both NOEMA-3 archives first. Expected src/train.py and runs/C/best.pt")
    if args.batch_size < 1 or (not args.check_only and args.output_dir.exists()):
        parser.error("Use a positive batch size and a new output directory")
    sys.path.insert(0, str(bundle))
    import torch
    from src import dataset, evaluate, train
    if (Path(train.__file__).resolve() != bundle / "src/train.py"
            or not hasattr(evaluate, "coordinate_scores")):
        raise ValueError("Missing coordinate release code")
    ck = torch.load(checkpoint, map_location="cpu", weights_only=True)
    spec = ck["spec"]
    if spec["condition"] != "C_position" or spec.get("answer_format") != "digits":
        raise ValueError("Expected a C_position coordinate checkpoint")
    data = args.data_dir
    rows = dataset.load_training_rows(data, "C_position", manifest="val.jsonl", variants="original")
    if (len(rows) != spec["val_examples"] or
            train.file_hash(data / "val.jsonl") != spec["val_manifest_sha256"] or
            train.dataset_fingerprint(data, rows) != spec["val_sha256"]):
        raise ValueError("Validation data differs from the checkpoint's recorded split")
    info = dict(checkpoint_sha256=train.file_hash(checkpoint), epoch=ck["epoch"],
                validation_sha256=spec["val_sha256"], n=len(rows), split="val",
                reference_answer_accuracy=ck["val_accuracy"])
    if args.check_only:
        print(json.dumps(info, indent=2))
        return
    device = train.resolve_device(args.device)
    model, processor = train.build_model(spec, device)
    train.restore_weights(model, ck["weights"])
    if not processor.coordinate_mode or model.aux_head.out_features != 36:
        raise ValueError("Expected a coordinate model with a 36-cell position head")
    records = predict(model, processor, data, rows, args.batch_size, device)
    metrics = summarize(records)
    info.update(device=str(device), batch_size=args.batch_size, torch=str(torch.__version__),
                matches_reference=metrics["final_answer"]["accuracy"] == ck["val_accuracy"])
    args.output_dir.mkdir(parents=True, exist_ok=False)
    (args.output_dir / "predictions.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in records))
    report = dict(run=info, metrics=metrics)
    train.dump_json(args.output_dir / "summary.json", report)
    print(json.dumps(report, indent=2))
    if not info["matches_reference"]:
        print("Check device, precision and batching before comparing to published scores.", file=sys.stderr)


if __name__ == "__main__":
    main()
