"""Check paired inputs and the B-group visual target without taking an optimizer step."""
import argparse
import os
from pathlib import Path
import tempfile

from PIL import Image
import torch

from .v2_data import make_splits, SpatialTargets, slot_errors
from .v2_pilot import base_spec, extra_hashes, v2_model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=Path(os.environ.get("RS_PROJECT", ".")),
                        help="Directory containing data/")
    parser.add_argument("--exclude-metadata", action="append", type=Path,
                        help="JSON containing prior map digests (repeatable)")
    parser.add_argument("--allow-cpu", action="store_true", help="Allow a CPU-only integration check")
    args = parser.parse_args()
    previous_paths = args.exclude_metadata
    if previous_paths is None:
        previous_paths = [Path(os.environ["RS_PREV"])] if "RS_PREV" in os.environ else []
    previous = extra_hashes(previous_paths)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu" and not args.allow_cpu:
        parser.error("No GPU available. Use --allow-cpu for a CPU-only check.")
    with tempfile.TemporaryDirectory(dir=os.environ.get("RS_JOB")) as td:
        root, splits, _ = make_splits(args.project, Path(td), 4, 4, 512701, previous)
        assert (len(splits["train"]), len(splits["hold"])) == (8, 16)
        for original, edited in zip(splits["train"][::2], splits["train"][1::2], strict=True):
            assert original["family_id"] == edited["family_id"]
            assert original["actions"] == edited["actions"] and original["choices"] == edited["choices"]
            assert original["answer_index"] != edited["answer_index"]
            with Image.open(root / original["image"]) as img:
                assert img.size == (336, 336)
        spec = dict(base_spec(args.project), condition="B_visual", gradient_checkpointing=False)
        spec.setdefault("seed", 4776)
        model, processor = v2_model(spec, device, 32)
        encoder = SpatialTargets(model.visual, processor.image_processor, root, seed=120789, width=32)
        delta, mask = encoder.build(splits["train"][:2])
        assert delta.shape == (2, 4, 36, 32) and torch.isfinite(delta).all()
        assert slot_errors(delta, delta, mask).max().item() == 0
        assert slot_errors(torch.zeros_like(delta), delta, mask).mean().item() > 0
    print("Input pairs and spatial targets verified on", device, flush=True)


if __name__ == "__main__":
    main()
