"""Optional CPU-only generation of new fixed dataset versions.

The current data/train-v2 export already exists; do not run this before every
training job. core saves original-only train/val/test splits with reserved wall
layouts. pilot/paired preserve optional extension-generation workflows.
Entry point: python -m src.data_tool.generate core --output NEW_DIR ...
This module never loads Qwen or starts training and refuses core overwrites."""

import argparse
import hashlib
import json
import random
import tempfile
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from ..coords import CELLS
from ..dataset import load_records
from .grid import render_grid, simulate

ACTIONS = ("up", "down", "left", "right")

VARIANTS = ("original", "relevant", "irrelevant", "appearance")

LETTERS = "ABCD"

MIN_WALLS, MAX_WALLS = 4, 8


@dataclass(frozen=True)
class Scene:
    """Immutable wall layout, post-action trajectory and palette for one rendered view."""

    walls: tuple
    positions: tuple
    style: str = "original"


def map_hash(walls):
    """Hash only the one-based wall coordinates, independent of scene or agent."""
    coords = sorted(walls)
    return hashlib.sha256(
        json.dumps(coords, separators=(",", ":")).encode()
    ).hexdigest()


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
        elif (
            "irrelevant" not in scenes
            and old not in visited
            and new not in visited
            and positions == original
        ):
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
    free = [
        cell
        for cell in CELLS
        if cell not in endpoints
        and all(cell not in view.walls for view in scenes.values())
    ]
    near = [
        cell
        for cell in free
        if abs(cell[0] - start[0]) + abs(cell[1] - start[1]) <= horizon
    ]
    distractors = rng.sample(near, min(len(near), 2))
    distractors += rng.sample(
        [cell for cell in free if cell not in distractors], 2 - len(distractors)
    )
    choices = list(endpoints) + distractors
    rng.shuffle(choices)
    return (start, actions, choices, scenes), None


def write_family(root, family_id, sample, cell_size, inputs, targets, letter_counts):
    """Save one pilot family as initial/post-move PNGs and aligned manifests."""
    start, actions, choices, scenes = sample
    for variant in VARIANTS:
        scene = scenes[variant]
        folder = Path("images", family_id, variant)
        (root / folder).mkdir(parents=True)
        paths = []
        for step, position in enumerate((start, *scene.positions)):
            path = folder / f"step-{step}.png"
            image = render_grid(
                scene.walls, position, style=scene.style, cell_size=cell_size
            )
            image.save(root / path)
            paths.append(path.as_posix())
        key = {"family_id": family_id, "variant": variant, "horizon": len(actions)}
        inp = dict(key, image=paths[0], actions=actions, choices=choices)
        answer_index = choices.index(scene.positions[-1])
        target = dict(
            key,
            start=start,
            walls=scene.walls,
            positions=scene.positions,
            frames=paths[1:],
            answer_index=answer_index,
        )
        inputs.write(json.dumps(inp) + "\n")
        targets.write(json.dumps(target) + "\n")
        letter_counts[variant][LETTERS[answer_index]] += 1


def file_hash(path):
    """Return a SHA-256 digest of the exact file bytes."""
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
        with (
            (root / "inputs.jsonl").open("w", encoding="utf-8") as inputs,
            (root / "targets.jsonl").open("w", encoding="utf-8") as targets,
        ):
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
                        raise RuntimeError(
                            f"Could not construct {count} eligible {horizon}-step families."
                        )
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
                    write_family(
                        root, family_id, sample, cell_size, inputs, targets, letters
                    )
                    accepted += 1
                audits[str(horizon)] = dict(
                    seed=stream_seed,
                    attempts=attempts,
                    accepted=accepted,
                    rejections=dict(reasons),
                    answer_letters=letters,
                )
        manifests = {
            name: file_hash(root / name) for name in ("inputs.jsonl", "targets.jsonl")
        }
        metadata = dict(
            schema_version=1,
            split="development_pilot",
            seed=seed,
            cell_size=cell_size,
            n_families=one_step + four_step,
            n_records=4 * (one_step + four_step),
            n_unique_wall_maps=len(used_maps),
            wall_count_range=[MIN_WALLS, MAX_WALLS],
            style_scope="Both render styles in this export are for development only.",
            coordinate_convention="one-based (row, column), top left is (1, 1)",
            answer_index_convention="zero-based index in the corresponding input choices",
            by_horizon=audits,
            manifest_sha256=manifests,
            families=map_manifest,
        )
        (root / "metadata.json").write_text(
            json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
        )
        root.rename(output)
    return metadata


def _letter_pairs(n, rng):
    """Build shuffled, approximately balanced original/edited answer-index pairs."""
    pairs = []
    for block in range((n + 3) // 4):
        letters = list(range(4))
        rng.shuffle(letters)
        shift = 1 + block % 3
        pairs.extend((a, (a + shift) % 4) for a in letters)
    pairs = pairs[:n]
    rng.shuffle(pairs)
    return pairs


def _choices(choices, endpoints, pair, rng):
    """Place paired endpoints at specified choice indices and fill distractors."""
    spare = [cell for cell in choices if cell not in endpoints]
    rng.shuffle(spare)
    slots = dict(zip(pair, endpoints, strict=True))
    return [slots[i] if i in slots else spare.pop() for i in range(4)]


def _row(root, family_id, v, scene, start, actions, choices, axis_labels):
    """Save the initial and four post-move PNGs, then return one flat task record."""
    folder = Path("images", family_id, v)
    (root / folder).mkdir(parents=True)
    paths = []
    for step, cell in enumerate((start, *scene.positions)):
        path = folder / f"step-{step}.png"
        render_grid(
            scene.walls, cell, style=scene.style, cell_size=56, axis_labels=axis_labels
        ).save(root / path)
        paths.append(path.as_posix())
    return dict(
        family_id=family_id,
        variant=v,
        horizon=4,
        image=paths[0],
        actions=list(actions),
        choices=[list(c) for c in choices],
        frames=paths[1:],
        positions=[list(c) for c in scene.positions],
        start=list(start),
        walls=[list(c) for c in scene.walls],
        answer_index=choices.index(scene.positions[-1]),
    )


def generate_pairs(
    project: Path,
    output: Path,
    n_train: int,
    n_hold: int,
    seed: int,
    previous_hashes: set[str],
    axis_labels=False,
):
    """Atomically create or reopen a fixed dataset at the output path."""
    from ..evaluate import render_labeled_views

    project, output = Path(project), Path(output)
    if min(n_train, n_hold) < 1:
        raise ValueError("Both splits need at least one family")
    old = json.loads((project / "data/train-v1/split_layouts.json").read_text())
    forbidden = set(previous_hashes)
    for key in (
        "training_originals_in_manifest_order",
        "development_layouts",
        "unrendered_training_family_edits",
    ):
        forbidden.update(old[key])
    if not all(isinstance(h, str) and len(h) == 64 for h in forbidden):
        raise ValueError("Expected SHA-256 strings for excluded layouts")
    cfg = dict(
        version=2,
        seed=seed,
        n_train=n_train,
        n_hold=n_hold,
        excluded_map_count=len(forbidden),
        excluded_sha256=hashlib.sha256(
            "\n".join(sorted(forbidden)).encode()
        ).hexdigest(),
    )
    if axis_labels:
        cfg["axis_labels"] = True
    output.parent.mkdir(parents=True, exist_ok=True)
    data = output
    if data.is_dir():
        info = json.loads((data / "metadata.json").read_text())
        if info["configuration"] != cfg:
            raise ValueError(
                f"Existing dataset differs from requested configuration: {data}"
            )
        splits = {}
        for split in ("train", "hold"):
            raw = (data / f"{split}.jsonl").read_bytes()
            if hashlib.sha256(raw).hexdigest() != info["manifest_sha256"][split]:
                raise ValueError(f"Manifest changed since generation: {split}")
            splits[split] = [json.loads(line) for line in raw.splitlines()]
        return data, splits, info

    used_walls = set()
    used_hashes = set(forbidden)
    splits = {"train": [], "hold": []}
    info = dict(
        configuration=cfg,
        families={},
        manifest_sha256={},
        answer_letter_counts={},
        map_hashes={},
    )
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        root = Path(tmp) / "data"
        root.mkdir()
        for split, n, variants in (
            ("train", n_train, ("original", "relevant")),
            ("hold", n_hold, VARIANTS),
        ):
            rng = random.Random(f"reasonspace-v2/maps/{seed}/{split}")
            choice_rng = random.Random(f"reasonspace-v2/choices/{seed}/{split}")
            pairs = _letter_pairs(n, choice_rng)
            families, split_hashes = [], []
            counts = {v: Counter() for v in variants}
            for attempt in range(200 * n):
                sample, rejection = draw_family(rng, 4, used_walls)
                if rejection:
                    continue
                start, actions, choices, scenes = sample
                hashes = {
                    v: map_hash(scenes[v].walls)
                    for v in ("original", "relevant", "irrelevant")
                }
                current = set(hashes.values())
                if len(current) != 3 or not current.isdisjoint(used_hashes):
                    continue
                used_hashes.update(current)
                used_walls.update(scenes[v].walls for v in hashes)
                i = len(families)
                family_id = f"v2-{seed}-{split}-{i:05d}"
                end = (
                    scenes["original"].positions[-1],
                    scenes["relevant"].positions[-1],
                )
                choices = _choices(choices, end, pairs[i], choice_rng)
                families.append(dict(family_id=family_id, map_sha256=hashes))
                split_hashes.extend(hashes.values())
                for v in variants:
                    row = _row(
                        root,
                        family_id,
                        v,
                        scenes[v],
                        start,
                        actions,
                        choices,
                        axis_labels,
                    )
                    splits[split].append(row)
                    counts[v]["ABCD"[row["answer_index"]]] += 1
                if len(families) == n:
                    break
            if len(families) != n:
                raise RuntimeError(f"Could not generate {n} novel families")
            info["families"][split] = families
            info["map_hashes"][split] = split_hashes
            info["answer_letter_counts"][split] = counts
            path = root / f"{split}.jsonl"
            path.write_text("".join(json.dumps(row) + "\n" for row in splits[split]))
            info["manifest_sha256"][split] = hashlib.sha256(
                path.read_bytes()
            ).hexdigest()
        (root / "metadata.json").write_text(json.dumps(info, indent=2) + "\n")
        if axis_labels:
            official = project / "data/extension_set"
            rows = load_records(official / "inputs.jsonl").values()
            render_labeled_views(
                official,
                root / "official_h4",
                (
                    (r["family_id"], r["variant"], r["image"])
                    for r in rows
                    if r["horizon"] == 4
                ),
            )
        root.rename(data)
    return data, splits, info


def read_exclusions(paths):
    """Accept existing layout manifests and pilot metadata without loading a model."""
    hashes = set()

    def walk(value):
        if (
            isinstance(value, str)
            and len(value) == 64
            and all(c in "0123456789abcdef" for c in value)
        ):
            hashes.add(value)
        elif isinstance(value, dict):
            for key, item in value.items():
                if key not in {"manifest_sha256", "sha256", "configuration"}:
                    walk(item)
        elif isinstance(value, list):
            for item in value:
                walk(item)

    for path in paths:
        walk(json.loads(Path(path).read_text()))
    return hashes


def generate_core(
    output,
    extension_set,
    n_train=2000,
    n_val=200,
    n_test=200,
    seed=4777,
    axis_labels=False,
):
    """Save original-only splits once; never generate data during training.

    Each split balances answer letter and whether removing all walls changes
    the endpoint. Wall layouts are disjoint across splits and extension data.
    This new export is not byte-identical to the historical training release.
    """
    counts = dict(train=n_train, val=n_val, test=n_test)
    if any(type(n) is not int or n <= 0 or n % 8 for n in counts.values()):
        raise ValueError("Each split size must be a positive multiple of eight")
    output, extension_set = Path(output), Path(extension_set)
    if output.exists():
        raise FileExistsError(f"Output already exists: {output}")
    exclusions = read_exclusions([extension_set / "metadata.json"])
    if not exclusions:
        raise ValueError("Extension metadata contains no reserved wall layouts")
    used = set(exclusions)
    output.parent.mkdir(parents=True, exist_ok=True)
    metadata = dict(
        format="reasonspace-original-v2",
        seed=seed,
        cell_size=56,
        axis_labels=axis_labels,
        variants=["original"],
        horizon=4,
        coordinate_convention="one-based (row, column); top left is (1, 1)",
        answer_index_convention="zero-based index into choices",
        reserved_extension_maps=sorted(exclusions),
        extension_metadata_sha256=file_hash(extension_set / "metadata.json"),
        manifest_sha256={},
        splits={},
        image_content_sha256={},
        sampling="Equal quotas for answer letter x endpoint changes without walls",
    )
    with tempfile.TemporaryDirectory(prefix=".reasonspace-", dir=output.parent) as tmp:
        base = Path(tmp) / "core"
        base.mkdir()
        for split, count in counts.items():
            rng = random.Random(f"reasonspace-original/{seed}/{split}")
            quota = count // 8
            strata = Counter()
            rows, layouts = [], []
            attempts = 0
            while len(rows) < count:
                attempts += 1
                if attempts > count * 1000:
                    raise RuntimeError(f"Unable to fill {split} quotas")
                walls = tuple(
                    sorted(rng.sample(CELLS, rng.randint(MIN_WALLS, MAX_WALLS)))
                )
                wall_hash = map_hash(walls)
                if wall_hash in used:
                    continue
                start = rng.choice([c for c in CELLS if c not in walls])
                actions = tuple(rng.choices(ACTIONS, k=4))
                positions = simulate(start, actions, walls)
                wall_critical = simulate(start, actions, ())[-1] != positions[-1]
                letter = rng.randrange(4)
                key = (letter, wall_critical)
                if strata[key] >= quota:
                    continue
                distractors = [
                    c for c in CELLS if c not in walls and c != positions[-1]
                ]
                near = [
                    c
                    for c in distractors
                    if abs(c[0] - start[0]) + abs(c[1] - start[1]) <= 4
                ]
                choices = rng.sample(near, min(3, len(near)))
                choices += rng.sample(
                    [c for c in distractors if c not in choices], 3 - len(choices)
                )
                rng.shuffle(choices)
                choices.insert(letter, positions[-1])
                family_id = f"{split}-4step-{len(rows):05d}"
                row = _row(
                    base,
                    family_id,
                    "original",
                    Scene(walls, positions),
                    start,
                    actions,
                    choices,
                    axis_labels,
                )
                rows.append(row)
                used.add(wall_hash)
                layouts.append(wall_hash)
                strata[key] += 1
            rng.shuffle(rows)
            manifest = base / f"{split}.jsonl"
            manifest.write_text("".join(json.dumps(row) + "\n" for row in rows))
            metadata["manifest_sha256"][split] = file_hash(manifest)
            metadata["splits"][split] = dict(
                records=count,
                wall_maps=sorted(layouts),
                attempts=attempts,
                strata={
                    f"{LETTERS[a]}:wall_critical={str(b).lower()}": strata[a, b]
                    for a in range(4)
                    for b in (False, True)
                },
            )
            for row in rows:
                for name in [row["image"], *row["frames"]]:
                    metadata["image_content_sha256"][name] = file_hash(base / name)
        (base / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
        (base / "README.md").write_text(
            "# ReasonSpace fixed original-only dataset\n\n"
            "Generated before training. train.jsonl: 2,000 training examples in the default export; "
            "val.jsonl: 200 model-selection examples; test.jsonl: 200 final-test examples. "
            "Use metadata.json for the actual counts. All three splits have disjoint wall layouts "
            "and exclude the reserved extension layouts. Each example has an initial PNG, four "
            "post-move PNGs, four moves, four ordered choices, the correct answer index, and "
            "simulator states. Coordinates are one-based (row, column); answer_index is zero-based.\n\n"
            "A/B/C share these exact rows. A uses answer_index; B additionally uses frames; "
            "C additionally uses positions. Only image, actions and choices enter the model prompt. "
            "start, walls, positions and post-move frames are labels/audit information, not extra "
            "inference inputs. Never tune on test.jsonl. Do not regenerate between runs.\n\n"
            "This version uses original views only, balanced answer letters and wall-critical "
            "endpoints. See metadata.json for coordinate-axis settings and SHA-256 hashes. "
            "It is a new dataset version, not a reproduction of historical training metrics.\n"
        )
        base.rename(output)
    return metadata


def main():
    """Dispatch the command-line entry point; importing this module performs no work."""
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="kind", required=True)
    core = commands.add_parser("core", help="Save original-only train/val/test splits")
    core.add_argument("--output", type=Path, required=True)
    core.add_argument("--extension-set", type=Path, default=Path("data/extension_set"))
    core.add_argument("--n-train", type=int, default=2000)
    core.add_argument("--n-val", type=int, default=200)
    core.add_argument("--n-test", type=int, default=200)
    core.add_argument("--seed", type=int, default=4777)
    core.add_argument("--axis-labels", action="store_true")
    pilot = commands.add_parser(
        "pilot", help="Generate the original development schema"
    )
    pilot.add_argument("--output", type=Path, required=True)
    pilot.add_argument("--one-step", type=int, default=60)
    pilot.add_argument("--four-step", type=int, default=60)
    pilot.add_argument("--seed", type=int, default=4776)
    pilot.add_argument("--cell-size", type=int, default=56)
    paired = commands.add_parser(
        "paired", help="Generate a fixed original/edited training dataset; no training"
    )
    paired.add_argument("--output", type=Path, required=True)
    paired.add_argument(
        "--project",
        type=Path,
        default=Path("."),
        help="Root containing prior data/train-v1 and extension_set",
    )
    paired.add_argument("--n-train", type=int, default=8)
    paired.add_argument("--n-hold", type=int, default=64)
    paired.add_argument("--seed", type=int, default=120789)
    paired.add_argument("--axis-labels", action="store_true")
    paired.add_argument("--exclude-metadata", type=Path, action="append", default=[])
    args = parser.parse_args()
    if args.kind == "core":
        info = generate_core(
            args.output,
            args.extension_set,
            args.n_train,
            args.n_val,
            args.n_test,
            args.seed,
            args.axis_labels,
        )
        print(json.dumps({k: v["records"] for k, v in info["splits"].items()}))
    elif args.kind == "pilot":
        info = generate_pilot(
            args.output, args.one_step, args.four_step, args.seed, args.cell_size
        )
        print(f"Wrote {info['n_records']} development views to {args.output}")
    else:
        root, splits, info = generate_pairs(
            args.project,
            args.output,
            args.n_train,
            args.n_hold,
            args.seed,
            read_exclusions(args.exclude_metadata),
            axis_labels=args.axis_labels,
        )
        print(
            f"Fixed dataset at {root}: {len(splits['train'])} training and {len(splits['hold'])} held-out views"
        )


if __name__ == "__main__":
    main()
