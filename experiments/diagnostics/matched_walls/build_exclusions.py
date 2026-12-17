"""Rebuild the frozen exclusion list, with no rendered images or model weights.

Run with Python 3.11 and Pillow, from the ReasonSpace checkout at 86e5201:
    python build_exclusions.py --repo . --output previous-layouts.txt
Only labels are materialized inside a temporary directory. The old pilot is
regenerated from seed 4776 and checked against its published layout hashes.
"""
import argparse
import contextlib
import hashlib
import io
import json
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch


PILOT = "0148728eb30fb9aa30834b1d23cc3aeb1f2a459a1f0667df05577b2f52726802"
CORE = {
    "train": "a9f665d699d47613995b0d91cda6ea36a7d0d5f387db0dfe988d29881bc37ca8",
    "val": "b6fcc8a6775e4c066fdcee187c9c899be461d01ad4ce31c35829fc132dbb4623",
    "test": "e777f0627e588fe6e24cab79432eb5aab7488c894579001c5992940fc00db625",
}


class SkipImage:
    def save(self, path):
        pass


def layout_bytes(layouts):
    return "".join(value + "\n" for value in sorted(layouts)).encode()


def verify(name, actual, expected):
    if actual != expected:
        raise ValueError(f"{name} mismatch: {actual} != {expected}")
    print(name, actual)


def build(repo, scratch):
    sys.path.insert(0, str(repo))
    from src.data_tool import generate as gen
    from experiments.diagnostics.wall_pairs import build as wall_pairs
    from experiments.core.coordinate import fresh

    # The reference generators interleave drawing and sampling. Suppress only
    # the image writes and checksums; retain exact manifest bytes and RNG order.
    file_hash = gen.file_hash

    def labels_only(path):
        return None if path.suffix == ".png" else file_hash(path)

    pilot = scratch / "data/extension_set"
    core = scratch / "data/train-v2"
    with patch.object(gen, "render_grid", return_value=SkipImage()), \
            patch.object(gen, "file_hash", labels_only):
        gen.generate_pilot(pilot)
        used = gen.read_exclusions([pilot / "metadata.json"])
        verify("pilot layouts", hashlib.sha256(layout_bytes(used)).hexdigest(), PILOT)
        metadata = gen.generate_core(core, pilot, axis_labels=True)
    for split, expected in CORE.items():
        verify(split, file_hash(core / f"{split}.jsonl"), expected)
        used.update(metadata["splits"][split]["wall_maps"])
    verify("pilot and core count", len(used), 2760)

    for module, out in [(wall_pairs, "outputs/wall_pairs"), (fresh, "outputs/exp3/fresh")]:
        dest = scratch / out
        design = json.loads(Path(module.__file__).with_name("design.json").read_text())
        with patch.object(module, "ROOT", scratch), patch.object(module, "DEST", dest), \
                patch.object(module, "render_grid", return_value=SkipImage()), \
                contextlib.redirect_stdout(io.StringIO()):
            module.generate()
        manifest = dest / "pairs.jsonl"
        verify(out, file_hash(manifest), design["manifest"])
        layouts = {gen.map_hash(json.loads(r)["walls"]) for r in manifest.read_text().splitlines()}
        verify("new layouts", len(layouts - used), design["unique_layouts"])
        used.update(layouts)
    verify("all layouts", len(used), 3480)
    return layout_bytes(used)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path.cwd())
    parser.add_argument("--output", type=Path, default=Path("previous-layouts.txt"))
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as work:
        data = build(args.repo.resolve(), Path(work))
    if args.output.exists() and args.output.read_bytes() != data:
        raise FileExistsError(f"Choose a new output path: {args.output}")
    args.output.write_bytes(data)
    print("exclusion list SHA-256", hashlib.sha256(data).hexdigest())
