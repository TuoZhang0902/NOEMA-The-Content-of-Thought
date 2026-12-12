"""Audit saved datasets independently of model training.

Recompute trajectories with replay (separate from the generation simulator),
check labels and rendered PNGs, and verify hashes/layout separation for core
exports. Validation reports dataset integrity, not model accuracy.
Entry point: python -m src.data_tool.validate data/train-v2"""

import argparse
import json
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path

from PIL import Image

from ..dataset import load_records
from .grid import render_grid

VARIANTS = {"original", "relevant", "irrelevant", "appearance"}
INPUT_FIELDS = {"family_id", "variant", "horizon", "image", "actions", "choices"}
MOVES = {"up": (-1, 0), "down": (1, 0), "left": (0, -1), "right": (0, 1)}


def require(condition, message):
    """Raise ValueError with an actionable dataset-integrity message on failure."""
    if not condition:
        raise ValueError(message)


def cell(raw):
    """Validate a JSON coordinate and return its one-based tuple representation."""
    require(
        isinstance(raw, list)
        and len(raw) == 2
        and all(type(x) is int and 1 <= x <= 6 for x in raw),
        f"Invalid cell {raw!r}",
    )
    return tuple(raw)


def replay(start, walls, actions):
    # Deliberately independent of the simulator used to generate the targets.
    """Independently recompute post-move positions, including blocked moves."""
    position = start
    trajectory = []
    for action in actions:
        require(action in MOVES, f"Unknown action {action!r}")
        dr, dc = MOVES[action]
        candidate = (position[0] + dr, position[1] + dc)
        if all(1 <= x <= 6 for x in candidate) and candidate not in walls:
            position = candidate
        trajectory.append(position)
    return trajectory


def check_png(root, name, walls, position, style, cell_size, axis_labels=False):
    """Compare a saved PNG against its declared scene and rendering settings."""
    path = Path(name)
    require(
        not path.is_absolute() and ".." not in path.parts,
        f"Nonportable PNG path {name}",
    )
    with Image.open(root / path) as actual:
        require(actual.format == "PNG", f"Expected PNG at {name}")
        reference = render_grid(
            walls, position, style=style, cell_size=cell_size, axis_labels=axis_labels
        )
        require(
            actual.size == reference.size
            and actual.mode == reference.mode
            and actual.tobytes() == reference.tobytes(),
            f"Incorrect scene in {name}",
        )


def check_view(root, inp, target, base_input, base_start, cell_size, axis_labels=False):
    """Validate one view, its trajectory, answer choice and saved frame images."""
    tag = f"{inp['family_id']}/{inp['variant']}"
    require(set(inp) == INPUT_FIELDS, f"Inference fields differ from schema in {tag}")
    for field in ("actions", "choices", "horizon"):
        require(inp[field] == base_input[field], f"Inconsistent {field} in {tag}")
    horizon = inp["horizon"]
    require(
        type(horizon) is int
        and horizon in (1, 4)
        and horizon == target["horizon"] == len(inp["actions"]),
        f"Invalid horizon in {tag}",
    )
    choices = [cell(x) for x in inp["choices"]]
    require(len(choices) == len(set(choices)) == 4, f"Invalid candidates in {tag}")
    start = cell(target["start"])
    wall_list = [cell(x) for x in target["walls"]]
    walls = frozenset(wall_list)
    require(
        start == base_start and start not in walls and len(wall_list) == len(walls),
        f"Invalid start or walls in {tag}",
    )
    positions = replay(start, walls, inp["actions"])
    require(
        positions == [cell(x) for x in target["positions"]],
        f"Trajectory mismatch in {tag}",
    )
    index = target["answer_index"]
    require(
        type(index) is int and 0 <= index < 4 and choices[index] == positions[-1],
        f"Incorrect candidate index in {tag}",
    )
    require(len(target["frames"]) == horizon, f"Frame count mismatch in {tag}")
    style = "appearance" if inp["variant"] == "appearance" else "original"
    for name, position in zip([inp["image"], *target["frames"]], [start, *positions]):
        check_png(root, name, walls, position, style, cell_size, axis_labels)
    return walls, positions


def check_edits(family_id, start, maps, paths):
    """Verify critical, irrelevant and appearance edits have their intended effects."""
    original, original_path = maps["original"], paths["original"]
    require(
        maps["appearance"] == original and paths["appearance"] == original_path,
        f"Appearance changed the map or route in {family_id}",
    )
    for variant in ("relevant", "irrelevant"):
        changed = maps[variant]
        require(
            len(changed - original) == len(original - changed) == 1,
            f"{variant} must relocate one wall in {family_id}",
        )
    require(
        paths["relevant"][-1] != original_path[-1],
        f"Relevant edit kept endpoint in {family_id}",
    )
    require(
        paths["irrelevant"] == original_path
        and (maps["irrelevant"] ^ original).isdisjoint([start, *original_path]),
        f"Irrelevant edit affected the route in {family_id}",
    )


def validate_pilot(root):
    """Audit all families, variants, manifests and PNGs in a development export."""
    root = Path(root)
    meta = json.loads((root / "metadata.json").read_text(encoding="utf-8"))
    require(
        meta["schema_version"] == 1 and meta["split"] == "development_pilot",
        "Expected schema v1 development pilot",
    )
    inputs, targets = (
        load_records(root / name) for name in ("inputs.jsonl", "targets.jsonl")
    )
    require(
        inputs and inputs.keys() == targets.keys(),
        "Input and target keys are empty or differ",
    )
    families = defaultdict(set)
    for family_id, variant in inputs:
        families[family_id].add(variant)

    all_maps = set()
    map_hashes = {}
    counts = Counter()
    letters = defaultdict(Counter)
    frame_count = 0
    for family_id, variants in families.items():
        require(variants == VARIANTS, f"Variant set mismatch in {family_id}")
        base = inputs[family_id, "original"]
        start = cell(targets[family_id, "original"]["start"])
        horizon = base["horizon"]
        maps, paths = {}, {}
        for variant in variants:
            key = (family_id, variant)
            maps[variant], paths[variant] = check_view(
                root, inputs[key], targets[key], base, start, meta["cell_size"]
            )
            letters[horizon, variant]["ABCD"[targets[key]["answer_index"]]] += 1
            frame_count += 1 + horizon
        check_edits(family_id, start, maps, paths)
        hashes = {}
        for variant in ("original", "relevant", "irrelevant"):
            walls = maps[variant]
            require(
                walls not in all_maps, f"Duplicate wall map in {family_id}/{variant}"
            )
            all_maps.add(walls)
            coords = json.dumps(sorted(walls), separators=(",", ":")).encode()
            hashes[variant] = sha256(coords).hexdigest()
        map_hashes[family_id] = hashes
        counts[horizon] += 1

    require(
        len(families) == meta["n_families"]
        and len(inputs) == meta["n_records"]
        and len(all_maps) == meta["n_unique_wall_maps"],
        "Metadata totals disagree with records",
    )
    stored_hashes = {
        entry["family_id"]: entry["map_sha256"] for entry in meta["families"]
    }
    require(
        len(meta["families"]) == len(families) and stored_hashes == map_hashes,
        "Wall-map hashes disagree with records",
    )
    for horizon in (1, 4):
        audit = meta["by_horizon"][str(horizon)]
        require(
            audit["accepted"] == counts[horizon]
            and audit["attempts"]
            == counts[horizon] + sum(audit["rejections"].values()),
            f"Eligibility counts disagree for horizon {horizon}",
        )
        for variant in VARIANTS:
            expected = {letter: letters[horizon, variant][letter] for letter in "ABCD"}
            require(
                expected == audit["answer_letters"][variant],
                "Answer-letter histogram mismatch",
            )
    for name in ("inputs.jsonl", "targets.jsonl"):
        require(
            sha256((root / name).read_bytes()).hexdigest()
            == meta["manifest_sha256"][name],
            f"Manifest hash mismatch for {name}",
        )
    return {
        "families": len(families),
        "views": len(inputs),
        "maps": len(all_maps),
        "pngs_checked": frame_count,
    }


def validate_fixed(root):
    """Audit a historical paired train/hold export and its split separation."""
    root = Path(root)
    meta = json.loads((root / "metadata.json").read_text())
    all_maps = set()
    views = 0
    images = 0
    for split in ("train", "hold"):
        path = root / (split + ".jsonl")
        require(
            sha256(path.read_bytes()).hexdigest() == meta["manifest_sha256"][split],
            f"Changed manifest: {split}",
        )
        rows = load_records(path)
        families = defaultdict(dict)
        for (family, variant), row in rows.items():
            families[family][variant] = row
        expected = {"original", "relevant"} if split == "train" else VARIANTS
        for family, variants in families.items():
            require(set(variants) == expected, f"Incomplete {split} family {family}")
            base = variants["original"]
            base_input = {k: base[k] for k in INPUT_FIELDS}
            start = cell(base["start"])
            maps = {}
            paths = {}
            for variant, row in variants.items():
                inp = {k: row[k] for k in INPUT_FIELDS}
                maps[variant], paths[variant] = check_view(
                    root,
                    inp,
                    row,
                    base_input,
                    start,
                    56,
                    meta["configuration"].get("axis_labels", False),
                )
                views += 1
                images += 5
            if split == "hold":
                check_edits(family, start, maps, paths)
            else:
                require(
                    len(maps["relevant"] - maps["original"])
                    == len(maps["original"] - maps["relevant"])
                    == 1,
                    "Critical edit must relocate one wall",
                )
                require(
                    paths["original"][-1] != paths["relevant"][-1],
                    "Critical edit must change endpoint",
                )
            for variant in expected - {"appearance"}:
                require(
                    maps[variant] not in all_maps,
                    "Wall map reused across families or splits",
                )
                all_maps.add(maps[variant])
    return dict(records=views, pngs=images, unique_wall_maps=len(all_maps))


def validate_core(root):
    """Independently replay labels, inspect PNGs and enforce split separation."""
    from ..dataset import load_training_rows

    root = Path(root)
    meta = json.loads((root / "metadata.json").read_text())
    require(meta["format"] == "reasonspace-original-v2", "Unknown core format")
    require(set(meta["splits"]) == {"train", "val", "test"}, "Missing split")
    used = set(meta["reserved_extension_maps"])
    seen_ids, seen_images = set(), set()
    result = {}
    for split, spec in meta["splits"].items():
        manifest = root / f"{split}.jsonl"
        require(
            sha256(manifest.read_bytes()).hexdigest() == meta["manifest_sha256"][split],
            f"Manifest hash mismatch: {split}",
        )
        rows = [json.loads(line) for line in manifest.read_text().splitlines()]
        require(len(rows) == spec["records"], f"Wrong row count: {split}")
        strata, layouts = Counter(), []
        for row in rows:
            require(
                row["variant"] == "original" and row["horizon"] == 4,
                "Not an original four-step row",
            )
            require(row["family_id"] not in seen_ids, "Duplicate family across splits")
            seen_ids.add(row["family_id"])
            start = cell(row["start"])
            walls = {cell(c) for c in row["walls"]}
            require(
                4 <= len(walls) == len(row["walls"]) <= 8 and start not in walls,
                "Invalid start or walls",
            )
            layout_hash = sha256(
                json.dumps(sorted(walls), separators=(",", ":")).encode()
            ).hexdigest()
            require(
                layout_hash not in used,
                "Wall layout overlaps another split or extension set",
            )
            used.add(layout_hash)
            layouts.append(layout_hash)
            require(
                len(row["actions"]) == len(row["positions"]) == len(row["frames"]) == 4,
                "Wrong trajectory length",
            )
            positions = replay(start, walls, row["actions"])
            require(
                positions == [cell(c) for c in row["positions"]],
                "Incorrect intermediate position",
            )
            choices = [cell(c) for c in row["choices"]]
            index = row["answer_index"]
            require(
                type(index) is int
                and 0 <= index < 4
                and len(choices) == len(set(choices)) == 4
                and choices[index] == positions[-1],
                "Incorrect answer or choices",
            )
            critical = replay(start, set(), row["actions"])[-1] != positions[-1]
            strata[f"{'ABCD'[index]}:wall_critical={str(critical).lower()}"] += 1
            for name, pos in zip(
                [row["image"], *row["frames"]], [start, *positions], strict=True
            ):
                require(name not in seen_images, "PNG path reused across examples")
                check_png(
                    root,
                    name,
                    walls,
                    pos,
                    "original",
                    meta["cell_size"],
                    meta["axis_labels"],
                )
                require(
                    sha256((root / name).read_bytes()).hexdigest()
                    == meta["image_content_sha256"][name],
                    f"PNG hash mismatch: {name}",
                )
                seen_images.add(name)
        require(sorted(layouts) == spec["wall_maps"], "Layout inventory mismatch")
        require(
            dict(strata) == spec["strata"]
            and set(strata.values()) == {len(rows) // 8}
            and len(strata) == 8,
            "Stratum imbalance",
        )
        # Exercise the exact loader used by all three training objectives.
        for condition in ("A_answer", "B_visual", "C_position"):
            loaded = load_training_rows(
                root, condition, manifest=f"{split}.jsonl", variants="original"
            )
            require(len(loaded) == len(rows), f"Loader lost rows for {condition}")
        result[split] = dict(
            records=len(rows),
            pngs=5 * len(rows),
            answer_letters={
                c: sum(v for k, v in strata.items() if k.startswith(c + ":"))
                for c in "ABCD"
            },
        )
    require(
        seen_images == set(meta["image_content_sha256"]),
        "Unexpected image hash entries",
    )
    require(
        seen_images
        == {p.relative_to(root).as_posix() for p in (root / "images").rglob("*.png")},
        "Unexpected/missing PNG files",
    )
    return dict(
        splits=result,
        pngs=len(seen_images),
        excluded_extension_maps=len(meta["reserved_extension_maps"]),
        status="passed",
    )


def main():
    """Dispatch the command-line entry point; importing this module performs no work."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    metadata = json.loads((args.directory / "metadata.json").read_text())
    if metadata.get("format") == "reasonspace-original-v2":
        print(json.dumps(validate_core(args.directory), indent=2))
        return
    result = (
        validate_fixed(args.directory)
        if (args.directory / "train.jsonl").exists()
        else validate_pilot(args.directory)
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
