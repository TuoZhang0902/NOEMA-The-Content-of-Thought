"""C7: Intermediate state intervention for spatial reasoning."""

import argparse
import json
import random
import sys
from pathlib import Path

import torch


def decode(model, inputs, positions, replacement=None):
    """Capture or replace intermediate hidden states."""

    layer = model.backbone.model.language_model.layers[
        model.middle_block - 1
    ]

    captured = []

    def hook(module, args, output):
        hidden = output if torch.is_tensor(output) else output[0]

        if replacement is None:
            captured.append(
                hidden[0, positions].detach().cpu()
            )
            return

        modified = hidden.clone()
        modified[0, positions] = replacement.to(hidden)

        if torch.is_tensor(output):
            return modified

        return (modified, *output[1:])

    handle = layer.register_forward_hook(hook)

    try:
        row = model(inputs)["logits"].argmax(-1)

        col = model(
            model.append_row(inputs, row)
        )["logits"].argmax(-1)

        answer = [row.item() + 1, col.item() + 1]

    finally:
        handle.remove()

    return answer, captured


@torch.inference_mode()
def main():
    """Evaluate baseline and intervention conditions."""

    parser = argparse.ArgumentParser()

    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=4776)

    args = parser.parse_args()

    if args.output.exists():
        raise FileExistsError("Choose a new output directory")

    bundle = args.bundle.resolve()
    sys.path.insert(0, str(bundle))

    from src import train, dataset

    assert Path(train.__file__).resolve() == bundle / "src/train.py"

    ck = torch.load(
        bundle / "runs/C/best.pt",
        map_location="cpu",
        weights_only=True
    )

    spec = ck["spec"]

    assert spec["condition"] == "C_position"
    assert spec["answer_format"] == "digits"
    assert ck["epoch"] == 5
    assert spec["aux_weight"] == 0.5

    data = Path("data/train-v2")

    rows = dataset.load_training_rows(
        data,
        "C_position",
        manifest="val.jsonl",
        variants="original"
    )

    assert len(rows) == 200
    assert train.dataset_fingerprint(data, rows) == spec["val_sha256"]

    device = train.resolve_device("cuda")

    model, processor = train.build_model(spec, device)
    train.restore_weights(model, ck["weights"])
    model.eval()

    print("Model:", spec["base"]["model"])
    print("Samples:", len(rows))
    print("Intervention layer:", model.middle_block)

    states = []
    records = []

    def prepare(row):
        """Locate the first three slots and adjacent control tokens."""

        inputs = dataset.collate_inputs(
            processor, data, [row]
        )

        inputs = {
            k: v.to(device) for k, v in inputs.items()
        }

        slots = model._slot_positions(
            inputs["input_ids"],
            inputs["attention_mask"].bool(),
            False
        )[0]

        assert len(slots) == 4

        control = slots[:3] - 1

        assert control.min().item() >= 0
        assert not torch.isin(control, slots).any()

        positions = torch.cat([slots[:3], control])

        return inputs, positions

    # Stage 1: collect baseline predictions and hidden states.
    print("Running baseline...", flush=True)

    for i, row in enumerate(rows):
        inputs, positions = prepare(row)

        answer, cache = decode(
            model, inputs, positions
        )

        assert len(cache) == 2

        if i == 0:
            same, _ = decode(
                model, inputs, positions, cache[0]
            )
            assert same == answer

            control_ids = inputs["input_ids"][0, positions[3:]]
            print(
                "Control tokens:",
                processor.tokenizer.convert_ids_to_tokens(
                    control_ids.tolist()
                )
            )

        states.append(cache[0])

        records.append({
            "family_id": row["family_id"],
            "gold": row["target"]["positions"][-1],
            "baseline": answer
        })

        if (i + 1) % 20 == 0:
            print("Baseline:", i + 1, flush=True)

    baseline = sum(
        r["baseline"] == r["gold"] for r in records
    ) / len(records)

    print("Baseline accuracy:", baseline, flush=True)

    if abs(baseline - ck["val_accuracy"]) > 1e-6:
        raise ValueError("Baseline accuracy mismatch")

    # Stage 2: assign a different donor map to each sample.
    order = list(range(len(rows)))
    random.Random(args.seed).shuffle(order)

    donor = dict(
        zip(order, order[1:] + order[:1])
    )

    # Stage 3: intervene on slots and adjacent control tokens.
    print("Running intervention...", flush=True)

    for i, row in enumerate(rows):
        inputs, positions = prepare(row)
        j = donor[i]

        assert i != j

        slot_answer, _ = decode(
            model,
            inputs,
            positions[:3],
            states[j][:3]
        )

        control_answer, _ = decode(
            model,
            inputs,
            positions[3:],
            states[j][3:]
        )

        records[i]["donor"] = rows[j]["family_id"]
        records[i]["slot_shuffle"] = slot_answer
        records[i]["control_shuffle"] = control_answer

        if (i + 1) % 20 == 0:
            print("Intervention:", i + 1, flush=True)

    # Stage 4: summarize paired outcomes.
    report = {
        "model": spec["base"]["model"],
        "epoch": ck["epoch"],
        "aux_weight": spec["aux_weight"],
        "seed": args.seed,
        "samples": len(records),
        "layer": model.middle_block,
        "validation_sha256": spec["val_sha256"],
        "baseline_accuracy": baseline
    }

    for key in ["slot_shuffle", "control_shuffle"]:
        correct = sum(
            r[key] == r["gold"] for r in records
        )

        changed = sum(
            r[key] != r["baseline"] for r in records
        )

        lost = sum(
            r["baseline"] == r["gold"]
            and r[key] != r["gold"]
            for r in records
        )

        gained = sum(
            r["baseline"] != r["gold"]
            and r[key] == r["gold"]
            for r in records
        )

        accuracy = correct / len(records)

        report[key] = {
            "accuracy": accuracy,
            "accuracy_drop_pp": round(
                (baseline - accuracy) * 100, 3
            ),
            "answers_changed": changed,
            "correct_to_wrong": lost,
            "wrong_to_correct": gained
        }

    # Stage 5: save summaries and individual predictions.
    args.output.mkdir(parents=True, exist_ok=False)

    (args.output / "summary.json").write_text(
        json.dumps(report, indent=2)
    )

    (args.output / "predictions.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in records)
    )

    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
