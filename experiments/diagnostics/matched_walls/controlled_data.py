"""Generate paired four-move paths with zero versus one internal wall collision.

python controlled_data.py --repo NOEMA --output wall-study --exclude exclusions.txt
Each exclusion is a wall-layout SHA-256 from the project's map_hash function.
Only the image and actions are used for coordinate inference.
"""
import argparse
import hashlib
import json
import random
import sys
import tempfile
from pathlib import Path


SEED = 47761216
DIRECTIONS = ("up", "down", "left", "right")


def stops(start, positions):
    return [i for i, (prev, cur) in enumerate(zip((start, *positions), positions), 1)
            if prev == cur]


def draw_pair(rng, step, direction, n_walls, used):
    from src.coords import CELLS
    from src.data_tool.generate import map_hash
    from src.data_tool.grid import simulate

    for _ in range(10000):
        start = rng.choice(CELLS)
        actions = rng.choices(DIRECTIONS, k=4)
        actions[step - 1] = direction
        control = simulate(start, actions, ())
        obstacle = control[step - 1]
        if stops(start, control) or obstacle == start:
            continue
        # A fourth-step blockage necessarily closes the control endpoint.
        if step < 4 and obstacle == control[-1]:
            continue
        blocked = simulate(start, actions, (obstacle,))
        if stops(start, blocked) != [step] or blocked[-1] == control[-1]:
            continue

        # All other walls, including the wall relocated onto the route,
        # start outside the union of both paths.
        occupied = {start, *control, *blocked}
        background = [cell for cell in CELLS if cell not in occupied]
        sample = rng.sample(background, n_walls)
        layouts = [sorted(sample), sorted([obstacle, *sample[1:]])]
        hashes = {map_hash(walls) for walls in layouts}
        if len(hashes) != 2 or not hashes.isdisjoint(used):
            continue
        for walls, expected in zip(layouts, (control, blocked)):
            if simulate(start, actions, walls) != expected:
                raise ValueError("Full-layout replay disagrees with designed path")
        used.update(hashes)
        return start, actions, layouts, (control, blocked)
    raise RuntimeError(f"No eligible pair for step {step}, direction {direction}")


def generate(root, per_step, seed, excluded, manifest_only):
    from src.coords import CELLS
    from src.data_tool.grid import render_grid

    rng = random.Random(seed)
    used = set(excluded)
    schedule = [(s, d, 4 + j % 5) for s in range(1, 5)
                for d in DIRECTIONS for j in range(per_step // 4)]
    rng.shuffle(schedule)
    image_digest = hashlib.sha256()
    (root / "images").mkdir(parents=True)
    manifest = root / "pairs.jsonl"
    with manifest.open("w", encoding="utf-8", newline="\n") as out:
        for i, (step, direction, n_walls) in enumerate(schedule):
            family = f"collision-{seed}-{i:04d}"
            start, actions, layouts, paths = draw_pair(rng, step, direction, n_walls, used)
            choices = [path[-1] for path in paths]
            other = [c for c in CELLS if c not in choices and all(c not in w for w in layouts)]
            choices.extend(rng.sample(other, 2))
            rng.shuffle(choices)
            for variant, walls, positions in zip(("control", "blocked"), layouts, paths):
                name = f"images/{family}-{variant}.png"
                if not manifest_only:
                    image = render_grid(walls, start, cell_size=56, axis_labels=True)
                    image_digest.update(image.tobytes())
                    image.save(root / name)
                events = ["move"] * 4
                if variant == "blocked":
                    events[step - 1] = "wall"
                record = dict(family_id=family, variant=variant, collision_step=step,
                              horizon=4, image=name, start=start, actions=actions, walls=walls,
                              positions=positions, events=events, endpoint=positions[-1],
                              choices=choices, answer_index=choices.index(positions[-1]))
                out.write(json.dumps(record) + "\n")
    info = dict(seed=seed, pairs=len(schedule), pairs_per_step=per_step,
                pairs_per_step_direction=per_step // 4, layouts=len(used) - len(excluded),
                excluded_layouts=len(excluded), axis_labels=True, cell_size=56,
                excluded_sha256=hashlib.sha256("\n".join(sorted(excluded)).encode()).hexdigest(),
                manifest_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest(),
                rgb_sha256=None if manifest_only else image_digest.hexdigest())
    (root / "metadata.json").write_text(json.dumps(info, indent=2) + "\n")
    return info


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path("."))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--exclude", type=Path, help="One prior wall layout hash per line")
    parser.add_argument("--per-step", type=int, default=200)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--manifest-only", action="store_true", help="Skip PNGs for checks")
    args = parser.parse_args()
    if args.per_step < 4 or args.per_step % 4:
        parser.error("--per-step must be a positive multiple of 4")
    if args.output.exists():
        parser.error("Use a new output path")
    excluded = set()
    if args.exclude:
        excluded = {line.strip() for line in args.exclude.read_text().splitlines() if line.strip()}
        if not excluded or any(len(h) != 64 or set(h) - set("0123456789abcdef") for h in excluded):
            parser.error("Expected at least one valid lowercase SHA-256 in the exclusions file")
    sys.path.insert(0, str(args.repo.resolve()))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as tmp:
        staging = Path(tmp) / "study"
        info = generate(staging, args.per_step, args.seed, excluded, args.manifest_only)
        staging.rename(args.output)
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
