"""Generate development-only ReasonSpace pilot families and separate answer targets."""
import argparse
from collections import Counter
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import random
import tempfile

from .grid import CELLS, simulate
from .render import render_grid


ACTIONS = ("up", "down", "left", "right")
VARIANTS = ("original", "relevant", "irrelevant", "appearance")
LETTERS = "ABCD"
MIN_WALLS, MAX_WALLS = 4, 8


@dataclass(frozen=True)
class Scene:
    walls: tuple
    positions: tuple
    style: str = "original"


def map_hash(walls):
    """Hash only the one-based wall coordinates, independent of scene or agent."""
    coords = sorted(walls)
    return hashlib.sha256(json.dumps(coords, separators=(",", ":")).encode()).hexdigest()


def draw_family(rng, horizon, used_maps):
    """Return (family, None) when both eligible wall edits exist, else a rejection reason."""
    walls = tuple(sorted(rng.sample(CELLS, rng.randint(MIN_WALLS, MAX_WALLS))))
    if walls in used_maps:
        return None, "duplicate_base_map"
    start = rng.choice([cell for cell in CELLS if cell not in walls])
    actions = tuple(rng.choices(ACTIONS, k=horizon))
    original = simulate(start, actions, walls)
    visited = {start, *original}
    empty = [cell for cell in CELLS if cell != start and cell not in walls]
    edits = [(old, new) for old in walls for new in empty]
    rng.shuffle(edits)
    scenes = {"original": Scene(walls, original)}
    for old, new in edits:
        edited = tuple(sorted((set(walls) - {old}) | {new}))
        if edited in used_maps:
            continue
        positions = simulate(start, actions, edited)
        if "relevant" not in scenes and positions[-1] != original[-1]:
            scenes["relevant"] = Scene(edited, positions)
        elif ("irrelevant" not in scenes and old not in visited and new not in visited
              and positions == original):
            scenes["irrelevant"] = Scene(edited, positions)
        if "relevant" in scenes and "irrelevant" in scenes:
            break
    if "relevant" not in scenes:
        return None, "no_available_relevant_edit"
    if "irrelevant" not in scenes:
        return None, "no_available_irrelevant_edit"

    scenes["appearance"] = Scene(walls, original, "appearance")
    endpoints = (original[-1], scenes["relevant"].positions[-1])
    # Nearby, unobstructed distractors reduce easy elimination by distance alone.
    free = [cell for cell in CELLS if cell not in endpoints
            and all(cell not in view.walls for view in scenes.values())]
    near = [cell for cell in free
            if abs(cell[0] - start[0]) + abs(cell[1] - start[1]) <= horizon]
    distractors = rng.sample(near, min(len(near), 2))
    distractors += rng.sample([cell for cell in free if cell not in distractors],
                              2 - len(distractors))
    choices = list(endpoints) + distractors
    rng.shuffle(choices)
    return (start, actions, choices, scenes), None


def write_family(root, family_id, sample, cell_size, inputs, targets, letter_counts):
    start, actions, choices, scenes = sample
    for variant in VARIANTS:
        scene = scenes[variant]
        folder = Path("images", family_id, variant)
        (root / folder).mkdir(parents=True)
        paths = []
        for step, position in enumerate((start, *scene.positions)):
            path = folder / f"step-{step}.png"
            image = render_grid(scene.walls, position, style=scene.style, cell_size=cell_size)
            image.save(root / path)
            paths.append(path.as_posix())
        key = {"family_id": family_id, "variant": variant, "horizon": len(actions)}
        inp = dict(key, image=paths[0], actions=actions, choices=choices)
        answer_index = choices.index(scene.positions[-1])
        target = dict(key, start=start, walls=scene.walls, positions=scene.positions,
                      frames=paths[1:], answer_index=answer_index)
        inputs.write(json.dumps(inp) + "\n")
        targets.write(json.dumps(target) + "\n")
        letter_counts[variant][LETTERS[answer_index]] += 1


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def generate_pilot(output, one_step=60, four_step=60, seed=4776, cell_size=56):
    """Create a fresh pilot directory atomically and return its audit metadata."""
    if min(one_step, four_step) < 0 or one_step + four_step == 0:
        raise ValueError("Use nonnegative family counts with at least one family.")
    output = Path(output)
    if output.exists():
        raise FileExistsError(f"Pilot output already exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    used_maps = set()
    map_manifest = []
    audits = {}
    with tempfile.TemporaryDirectory(prefix=".reasonspace-", dir=output.parent) as tmp:
        root = Path(tmp) / "pilot"
        root.mkdir()
        with (root / "inputs.jsonl").open("w", encoding="utf-8") as inputs, \
             (root / "targets.jsonl").open("w", encoding="utf-8") as targets:
            for horizon, count in ((1, one_step), (4, four_step)):
                # Distinct deterministic streams for the two pilot tasks.
                stream_seed = f"reasonspace-dev/{seed}/{horizon}"
                rng = random.Random(stream_seed)
                reasons = Counter()
                letters = {v: dict.fromkeys(LETTERS, 0) for v in VARIANTS}
                attempts = 0
                accepted = 0
                while accepted < count:
                    attempts += 1
                    if attempts > max(100, count * 100):
                        raise RuntimeError(f"Could not construct {count} eligible {horizon}-step families.")
                    sample, reason = draw_family(rng, horizon, used_maps)
                    if reason:
                        reasons[reason] += 1
                        continue
                    family_id = f"dev-{horizon}step-{accepted:04d}"
                    scenes = sample[3]
                    hashes = {}
                    for variant in ("original", "relevant", "irrelevant"):
                        walls = scenes[variant].walls
                        used_maps.add(walls)
                        hashes[variant] = map_hash(walls)
                    map_manifest.append({"family_id": family_id, "map_sha256": hashes})
                    write_family(root, family_id, sample, cell_size, inputs, targets, letters)
                    accepted += 1
                audits[str(horizon)] = dict(seed=stream_seed, attempts=attempts,
                                            accepted=accepted, rejections=dict(reasons),
                                            answer_letters=letters)
        manifests = {name: file_hash(root / name) for name in ("inputs.jsonl", "targets.jsonl")}
        metadata = dict(
            schema_version=1, split="development_pilot", seed=seed, cell_size=cell_size,
            n_families=one_step + four_step, n_records=4 * (one_step + four_step),
            n_unique_wall_maps=len(used_maps), wall_count_range=[MIN_WALLS, MAX_WALLS],
            style_scope="Both render styles in this export are for development only.",
            coordinate_convention="one-based (row, column), top left is (1, 1)",
            answer_index_convention="zero-based index in the corresponding input choices",
            by_horizon=audits, manifest_sha256=manifests, families=map_manifest,
        )
        (root / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
        root.rename(output)
    return metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--one-step", type=int, default=60)
    parser.add_argument("--four-step", type=int, default=60)
    parser.add_argument("--seed", type=int, default=4776)
    parser.add_argument("--cell-size", type=int, default=56, help="Pixels per grid cell")
    args = parser.parse_args()
    summary = generate_pilot(args.output, args.one_step, args.four_step, args.seed, args.cell_size)
    print(f"Wrote {summary['n_families']} dev families and {summary['n_records']} views to {args.output}")


if __name__ == "__main__":
    main()
