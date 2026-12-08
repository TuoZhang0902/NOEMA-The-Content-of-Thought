"""Replay a ReasonSpace development export and check its PNGs and manifests."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path

from PIL import Image

from .render import render_grid


VARIANTS = {"original", "relevant", "irrelevant", "appearance"}
INPUT_FIELDS = {"family_id", "variant", "horizon", "image", "actions", "choices"}
MOVES = {"up": (-1, 0), "down": (1, 0), "left": (0, -1), "right": (0, 1)}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def cell(raw):
    require(isinstance(raw, list) and len(raw) == 2 and
            all(type(x) is int and 1 <= x <= 6 for x in raw), f"Invalid cell {raw!r}")
    return tuple(raw)


def load_records(path):
    rows = {}
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            row = json.loads(line)
            key = (row["family_id"], row["variant"])
            require(key not in rows, f"Duplicate {key} at {path.name} line {line_number}")
            rows[key] = row
    return rows


def replay(start, walls, actions):
    # Deliberately independent of the simulator used to generate the targets.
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


def check_png(root, name, walls, position, style, cell_size):
    path = Path(name)
    require(not path.is_absolute() and ".." not in path.parts, f"Nonportable PNG path {name}")
    with Image.open(root / path) as actual:
        require(actual.format == "PNG", f"Expected PNG at {name}")
        reference = render_grid(walls, position, style=style, cell_size=cell_size)
        require(actual.size == reference.size and actual.mode == reference.mode and
                actual.tobytes() == reference.tobytes(), f"Incorrect scene in {name}")


def check_view(root, inp, target, base_input, base_start, cell_size):
    tag = f"{inp['family_id']}/{inp['variant']}"
    require(set(inp) == INPUT_FIELDS, f"Inference fields differ from schema in {tag}")
    for field in ("actions", "choices", "horizon"):
        require(inp[field] == base_input[field], f"Inconsistent {field} in {tag}")
    horizon = inp["horizon"]
    require(type(horizon) is int and horizon in (1, 4) and
            horizon == target["horizon"] == len(inp["actions"]), f"Invalid horizon in {tag}")
    choices = [cell(x) for x in inp["choices"]]
    require(len(choices) == len(set(choices)) == 4, f"Invalid candidates in {tag}")
    start = cell(target["start"])
    wall_list = [cell(x) for x in target["walls"]]
    walls = frozenset(wall_list)
    require(start == base_start and start not in walls and len(wall_list) == len(walls),
            f"Invalid start or walls in {tag}")
    positions = replay(start, walls, inp["actions"])
    require(positions == [cell(x) for x in target["positions"]], f"Trajectory mismatch in {tag}")
    index = target["answer_index"]
    require(type(index) is int and 0 <= index < 4 and choices[index] == positions[-1],
            f"Incorrect candidate index in {tag}")
    require(len(target["frames"]) == horizon, f"Frame count mismatch in {tag}")
    style = "appearance" if inp["variant"] == "appearance" else "original"
    for name, position in zip([inp["image"], *target["frames"]], [start, *positions]):
        check_png(root, name, walls, position, style, cell_size)
    return walls, positions


def check_edits(family_id, start, maps, paths):
    original, original_path = maps["original"], paths["original"]
    require(maps["appearance"] == original and paths["appearance"] == original_path,
            f"Appearance changed the map or route in {family_id}")
    for variant in ("relevant", "irrelevant"):
        changed = maps[variant]
        require(len(changed - original) == len(original - changed) == 1,
                f"{variant} must relocate one wall in {family_id}")
    require(paths["relevant"][-1] != original_path[-1], f"Relevant edit kept endpoint in {family_id}")
    require(paths["irrelevant"] == original_path and
            (maps["irrelevant"] ^ original).isdisjoint([start, *original_path]),
            f"Irrelevant edit affected the route in {family_id}")


def validate_pilot(root):
    root = Path(root)
    meta = json.loads((root / "metadata.json").read_text(encoding="utf-8"))
    require(meta["schema_version"] == 1 and meta["split"] == "development_pilot",
            "Expected schema v1 development pilot")
    inputs, targets = (load_records(root / name) for name in ("inputs.jsonl", "targets.jsonl"))
    require(inputs and inputs.keys() == targets.keys(), "Input and target keys are empty or differ")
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
                root, inputs[key], targets[key], base, start, meta["cell_size"])
            letters[horizon, variant]["ABCD"[targets[key]["answer_index"]]] += 1
            frame_count += 1 + horizon
        check_edits(family_id, start, maps, paths)
        hashes = {}
        for variant in ("original", "relevant", "irrelevant"):
            walls = maps[variant]
            require(walls not in all_maps, f"Duplicate wall map in {family_id}/{variant}")
            all_maps.add(walls)
            coords = json.dumps(sorted(walls), separators=(",", ":")).encode()
            hashes[variant] = sha256(coords).hexdigest()
        map_hashes[family_id] = hashes
        counts[horizon] += 1

    require(len(families) == meta["n_families"] and len(inputs) == meta["n_records"] and
            len(all_maps) == meta["n_unique_wall_maps"], "Metadata totals disagree with records")
    stored_hashes = {entry["family_id"]: entry["map_sha256"] for entry in meta["families"]}
    require(len(meta["families"]) == len(families) and stored_hashes == map_hashes,
            "Wall-map hashes disagree with records")
    for horizon in (1, 4):
        audit = meta["by_horizon"][str(horizon)]
        require(audit["accepted"] == counts[horizon] and
                audit["attempts"] == counts[horizon] + sum(audit["rejections"].values()),
                f"Eligibility counts disagree for horizon {horizon}")
        for variant in VARIANTS:
            expected = {letter: letters[horizon, variant][letter] for letter in "ABCD"}
            require(expected == audit["answer_letters"][variant], "Answer-letter histogram mismatch")
    for name in ("inputs.jsonl", "targets.jsonl"):
        require(sha256((root / name).read_bytes()).hexdigest() == meta["manifest_sha256"][name],
                f"Manifest hash mismatch for {name}")
    return {"families": len(families), "views": len(inputs), "maps": len(all_maps),
            "pngs_checked": frame_count}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_dir", type=Path)
    args = parser.parse_args()
    try:
        result = validate_pilot(args.data_dir)
    except (KeyError, OSError, TypeError, ValueError) as error:
        parser.exit(1, f"Pilot validation failed: {error}\n")
    print("Verified " + ", ".join(f"{count} {key}" for key, count in result.items()))


if __name__ == "__main__":
    main()
