"""Run greedy coordinate C inference on fixed control/blocked pairs.

Use --bundle for the patched NOEMA-3 source. The default checkpoint is
runs/C/best.pt within that bundle. Use --expected-epoch 3 explicitly for
the selected release checkpoint. Epoch-five last.pt is also supported.
"""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import torch


def read_pairs(path):
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    keys = set()
    for row in rows:
        key = row["family_id"], row["variant"]
        if key in keys or key[1] not in ("blocked", "control"):
            raise ValueError(f"Unexpected or repeated view: {key}")
        keys.add(key)
        if not 1 <= row["collision_step"] <= 4 or len(row["positions"]) != 4:
            raise ValueError(f"Invalid four-move labels: {key}")
        expected = ["move"] * 4
        if row["variant"] == "blocked":
            expected[row["collision_step"] - 1] = "wall"
        if row["events"] != expected or len(row["actions"]) != 4:
            raise ValueError(f"Unexpected collision pattern: {key}")
    if not rows or len(keys) != 2 * len({key[0] for key in keys}):
        raise ValueError("Expected complete control/blocked pairs")
    return rows


def read_checkpoint(path, args, train):
    digest = train.file_hash(path)
    if args.expected_sha256 and digest != args.expected_sha256.lower():
        raise ValueError(f"Checkpoint SHA-256 mismatch: {digest}")
    ck = torch.load(path, map_location="cpu", weights_only=True)
    spec = ck["spec"]
    if spec["condition"] != "C_position" or spec.get("answer_format") != "digits":
        raise ValueError("Expected a C_position coordinate checkpoint")
    if args.device == "cuda" and (spec["base"]["model"] != train.DEFAULT_MODEL
                                  or spec["base"]["revision"] != train.DEFAULT_REVISION):
        raise ValueError("Expected the pinned 3B backbone")
    epoch = ck.get("epoch")
    if epoch is None:
        last = ck["epoch_history"][-1]
        if ck["step"] != last["updates"]:
            raise ValueError("last.pt is not at an epoch boundary")
        epoch = last["epoch"]
    if epoch != args.expected_epoch or spec["aux_weight"] != args.expected_weight:
        raise ValueError(f"Found epoch {epoch}, position weight {spec['aux_weight']}")
    return spec, ck["weights"], digest


@torch.inference_mode()
def predict(model, processor, root, batch, device):
    from src.coords import CELLS
    from src.dataset import collate_inputs

    # The release validates a four-cell field even though the digit template
    # omits it. Give it the same dummy choices for all images, never the labels.
    prompts = [dict(image=r["image"], actions=r["actions"],
                    choices=[[1, 1], [1, 2], [1, 3], [1, 4]]) for r in batch]
    inputs = {k: t.to(device) for k, t in collate_inputs(processor, root, prompts).items()}
    first = model(inputs, return_slot_states=True)
    slots = model.aux_head(first["slot_states"].to(model.aux_head.weight.dtype))
    rows = first["logits"].argmax(-1)
    cols = model(model.append_row(inputs, rows))["logits"]
    if slots.shape != (len(batch), 4, 36) or first["logits"].shape != cols.shape or cols.shape != (len(batch), 6):
        raise ValueError("Unexpected shape for four positions and two coordinate digits")
    if not all(torch.isfinite(t).all() for t in (slots, first["logits"], cols)):
        raise ValueError("Nonfinite logits")
    finals = (6 * rows + cols.argmax(-1)).tolist()
    records = []
    for r, ids, final in zip(batch, slots.argmax(-1).tolist(), finals, strict=True):
        item = {key: r[key] for key in ("family_id", "variant", "collision_step", "events", "start", "actions")}
        item.update(gold=r["positions"], positions=[list(CELLS[i]) for i in ids], answer=list(CELLS[final]))
        records.append(item)
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--expected-epoch", type=int, default=5)
    parser.add_argument("--expected-weight", type=float, required=True)
    parser.add_argument("--expected-sha256")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("Use a positive batch size")
    bundle = args.bundle.resolve()
    sys.path.insert(0, str(bundle))
    from src import train, evaluate
    if Path(train.__file__).resolve() != bundle / "src/train.py" or not hasattr(evaluate, "coordinate_scores"):
        raise ValueError("Missing patched NOEMA-3 coordinate source")
    checkpoint = args.checkpoint or bundle / "runs/C/best.pt"
    spec, weights, sha = read_checkpoint(checkpoint, args, train)
    rows = read_pairs(args.manifest)
    root = args.manifest.parent
    images = hashlib.sha256()
    for r in rows:
        images.update(bytes.fromhex(train.file_hash(root / r["image"])))
    info = dict(checkpoint_sha256=sha, manifest_sha256=train.file_hash(args.manifest),
                images_sha256=images.hexdigest(), n=len(rows), epoch=args.expected_epoch,
                condition=spec["condition"], aux_weight=spec["aux_weight"], spec=spec,
                device=args.device, batch_size=args.batch_size, torch=str(torch.__version__))
    print(json.dumps(info), flush=True)
    if args.check_only:
        return
    device = train.resolve_device(args.device)
    out = args.output
    metadata, partial, final = out / "run.json", out / "partial.json", out / "predictions.jsonl"
    with train.own_output(out):
        records = []
        if metadata.exists():
            previous = json.loads(metadata.read_text())
            if not args.resume or any(previous[k] != v for k, v in info.items()):
                raise ValueError("Reuse requires --resume with matching data and checkpoint")
            if previous["status"] == "complete" and final.is_file():
                if previous["predictions_sha256"] != train.file_hash(final):
                    raise ValueError("Completed predictions have changed")
                print("Already complete")
                return
            if partial.is_file():
                records = json.loads(partial.read_text())
        elif final.exists() or partial.exists():
            raise FileExistsError("Choose a fresh output directory")
        train.dump_json(metadata, dict(info, status="running"))
        model, processor = train.build_model(spec, device)
        train.restore_weights(model, weights)
        if not processor.coordinate_mode or model.aux_head.out_features != 36:
            raise ValueError("Invalid coordinate model")
        model.eval()
        started = time.monotonic()
        for i in range(len(records), len(rows), args.batch_size):
            records.extend(predict(model, processor, root, rows[i:i + args.batch_size], device))
            if (i // args.batch_size) % 10 == 0 or len(records) == len(rows):
                train.dump_json(partial, records)
                print(f"{len(records)}/{len(rows)} views, {time.monotonic() - started:.1f}s", flush=True)
        content = "".join(json.dumps(r) + "\n" for r in records)
        train.replace_file(final, lambda path: path.write_text(content))
        info.update(status="complete", predictions_sha256=train.file_hash(final),
                    final_correct=sum(r["answer"] == r["gold"][-1] for r in records))
        train.dump_json(metadata, info)
        partial.unlink(missing_ok=True)
        print(f"Complete: {info['final_correct']}/{len(rows)} final answers correct", flush=True)


if __name__ == "__main__":
    main()
