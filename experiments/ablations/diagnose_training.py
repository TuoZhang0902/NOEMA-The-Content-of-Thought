"""Reproduce the 200-map training subset diagnostic for the epoch 3 model."""
import json
import random
import sys
from pathlib import Path

import torch


def main():
    bundle = Path("weights/coordinate-exp3").resolve()
    sys.path.insert(0, str(bundle))
    sys.path.insert(1, str(Path(__file__).resolve().parents[1] / "diagnostics"))
    from src import train, dataset
    from diagnose_positions import predict, summarize

    data = Path("data/train-v2")
    out = Path("outputs/coordinate-C-train200")
    if out.exists():
        raise FileExistsError(out)
    ck = torch.load(bundle / "runs/C/best.pt", map_location="cpu", weights_only=True)
    spec = ck["spec"]
    rows = dataset.load_training_rows(data, "C_position", manifest="train.jsonl", variants="original")
    if ck["epoch"] != 3 or train.file_hash(data / "train.jsonl") != spec["manifest_sha256"]:
        raise ValueError("Expected the original training split and epoch 3 checkpoint")
    rows = random.Random(42).sample(rows, 200)
    device = train.resolve_device("cuda")
    model, processor = train.build_model(spec, device)
    train.restore_weights(model, ck["weights"])
    records = predict(model, processor, data, rows, 1, device)
    out.mkdir(parents=True)
    train.dump_json(out / "summary.json", summarize(records))
    (out / "predictions.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records))


if __name__ == "__main__":
    main()
