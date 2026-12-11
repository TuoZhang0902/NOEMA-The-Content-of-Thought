"""Paired four-step maps and cell-local changes from frozen visual features."""
from collections import Counter
import hashlib
import io
import json
from pathlib import Path
import random
import tempfile

from PIL import Image
import torch
from torch.nn import functional as F

from src.data.generate import VARIANTS, draw_family, map_hash
from src.data.render_views import render_labeled_views
from src.data.validate import load_records
from src.data.grid import class_index
from src.data.render import render_grid


def _letter_pairs(n, rng):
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
    spare = [cell for cell in choices if cell not in endpoints]
    rng.shuffle(spare)
    slots = dict(zip(pair, endpoints, strict=True))
    return [slots[i] if i in slots else spare.pop() for i in range(4)]


def _row(root, family_id, v, scene, start, actions, choices, axis_labels):
    folder = Path("images", family_id, v)
    (root / folder).mkdir(parents=True)
    paths = []
    for step, cell in enumerate((start, *scene.positions)):
        path = folder / f"step-{step}.png"
        render_grid(scene.walls, cell, style=scene.style, cell_size=56, axis_labels=axis_labels).save(root / path)
        paths.append(path.as_posix())
    return dict(family_id=family_id, variant=v, horizon=4, image=paths[0], actions=list(actions),
                choices=[list(c) for c in choices], frames=paths[1:],
                positions=[list(c) for c in scene.positions], start=list(start),
                walls=[list(c) for c in scene.walls], answer_index=choices.index(scene.positions[-1]))


def make_splits(project: Path, output: Path, n_train: int, n_hold: int,
                seed: int, previous_hashes: set[str], axis_labels=False):
    """Atomically create, or reopen, the same seeded dataset under output/data."""
    project, output = Path(project), Path(output)
    if min(n_train, n_hold) < 1:
        raise ValueError("Both splits need at least one family")
    old = json.loads((project / "data/train-v1/split_layouts.json").read_text())
    forbidden = set(previous_hashes)
    for key in ("training_originals_in_manifest_order", "development_layouts",
                "unrendered_training_family_edits"):
        forbidden.update(old[key])
    if not all(isinstance(h, str) and len(h) == 64 for h in forbidden):
        raise ValueError("Expected SHA-256 strings for excluded layouts")
    cfg = dict(version=2, seed=seed, n_train=n_train, n_hold=n_hold,
               excluded_map_count=len(forbidden),
               excluded_sha256=hashlib.sha256("\n".join(sorted(forbidden)).encode()).hexdigest())
    if axis_labels:
        cfg["axis_labels"] = True
    output.mkdir(parents=True, exist_ok=True)
    data = output / "data"
    if data.is_dir():
        info = json.loads((data / "metadata.json").read_text())
        if info["configuration"] != cfg:
            raise ValueError(f"Existing dataset differs from requested configuration: {data}")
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
    info = dict(configuration=cfg, families={}, manifest_sha256={}, answer_letter_counts={}, map_hashes={})
    with tempfile.TemporaryDirectory(dir=output) as tmp:
        root = Path(tmp) / "data"
        root.mkdir()
        for split, n, variants in (("train", n_train, ("original", "relevant")),
                                   ("hold", n_hold, VARIANTS)):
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
                hashes = {v: map_hash(scenes[v].walls) for v in ("original", "relevant", "irrelevant")}
                current = set(hashes.values())
                if len(current) != 3 or not current.isdisjoint(used_hashes):
                    continue
                used_hashes.update(current)
                used_walls.update(scenes[v].walls for v in hashes)
                i = len(families)
                family_id = f"v2-{seed}-{split}-{i:05d}"
                end = (scenes["original"].positions[-1], scenes["relevant"].positions[-1])
                choices = _choices(choices, end, pairs[i], choice_rng)
                families.append(dict(family_id=family_id, map_sha256=hashes))
                split_hashes.extend(hashes.values())
                for v in variants:
                    row = _row(root, family_id, v, scenes[v], start, actions, choices, axis_labels)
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
            info["manifest_sha256"][split] = hashlib.sha256(path.read_bytes()).hexdigest()
        (root / "metadata.json").write_text(json.dumps(info, indent=2) + "\n")
        if axis_labels:
            official = project / "data/pilot-dev-v0"
            rows = load_records(official / "inputs.jsonl").values()
            render_labeled_views(official, root / "official_h4",
                                 ((r["family_id"], r["variant"], r["image"]) for r in rows if r["horizon"] == 4))
        root.rename(data)
    return data, splits, info


class SpatialTargets:
    """Per-cell differences of projected unit features from a frozen Qwen tower."""

    def __init__(self, vision, image_processor, data_root, seed=7739, width=32, axis_labels=False):
        self.vision, self.processor = vision, image_processor
        self.axis_labels = axis_labels
        self.root, self.width = Path(data_root), width
        d = vision.config.out_hidden_size
        if not 1 <= width <= d:
            raise ValueError("Projection width must fit the merged vision features")
        generator = torch.Generator(device="cpu").manual_seed(seed)
        matrix = torch.randn(d, width, generator=generator, dtype=torch.float32)
        self.projection = torch.linalg.qr(matrix, mode="reduced").Q.to(next(vision.parameters()).device)
        self.cache = {}

    @torch.no_grad()
    def _features(self, blobs):
        images = []
        for blob in blobs:
            with Image.open(io.BytesIO(blob)) as src:
                images.append(src.convert("RGB"))
        packed = self.processor(images=images, return_tensors="pt")
        param = next(self.vision.parameters())
        grid = packed["image_grid_thw"].to(param.device)
        result = self.vision(packed["pixel_values"].to(param), grid_thw=grid)
        merged = result if isinstance(result, torch.Tensor) else result.pooler_output
        side = self.vision.spatial_merge_size
        tokens = 13 if self.axis_labels else 12
        if any(t != 1 or h != tokens * side or w != tokens * side for t, h, w in grid.tolist()):
            raise ValueError(f"Expected a {tokens}x{tokens} post-merger token grid: {grid.tolist()}")
        # Qwen restores merged tokens to raster order. The 2x2 tokens inside
        # a map cell are adjacent spatially, not four successive raster tokens.
        raster = merged.float().reshape(len(images), tokens, tokens, -1)
        # The 28-pixel top and left labels each occupy one merged token.
        raster = raster[:, -12:, -12:, :]
        cell = raster.reshape(len(images), 6, 2, 6, 2, -1).mean((2, 4))
        cell = F.normalize(cell.reshape(len(images), 36, -1), dim=-1)
        return (cell @ self.projection).cpu()

    @torch.no_grad()
    def build(self, rows):
        if not rows:
            raise ValueError("Empty spatial target request")
        paths, missing, keys = {}, {}, []
        focus = torch.zeros(len(rows), 4, 36, dtype=torch.bool)
        for i, row in enumerate(rows):
            seq = [row["image"], *row["frames"]]
            if len(seq) != 5 or len(row["positions"]) != 4:
                raise ValueError("Expected initial image plus four target steps")
            ordered = []
            for name in seq:
                if name not in paths:
                    blob = (self.root / name).read_bytes()
                    digest = hashlib.sha256(blob).digest()
                    paths[name] = digest
                    if digest not in self.cache:
                        missing[digest] = blob
                ordered.append(paths[name])
            keys.append(ordered)
            focus[i, :, class_index(row["start"])] = True
            for j, cell in enumerate(row["positions"]):
                focus[i, j, class_index(cell)] = True
        ids = list(missing)
        mode = self.vision.training
        try:
            self.vision.eval()
            for i in range(0, len(ids), 8):
                batch_ids = ids[i:i + 8]
                block = self._features([missing[k] for k in batch_ids])
                self.cache.update(zip(batch_ids, block.unbind(), strict=True))
        finally:
            self.vision.train(mode)
        delta = torch.stack([torch.stack([self.cache[k] for k in seq[1:]]) - self.cache[seq[0]]
                             for seq in keys])
        if not torch.isfinite(delta).all():
            raise ValueError("Nonfinite visual-change targets")
        return delta, focus


def slot_errors(pred, target, focus):
    """Half full-grid MSE and half start/current-cell MSE, equally per step."""
    if pred.shape != target.shape or target.shape[:-1] != focus.shape or focus.dtype != torch.bool:
        raise ValueError("Inconsistent prediction, target or focus shape")
    cell_error = (pred.float() - target.float()).square().mean(-1)
    weight = focus.float()
    region = (cell_error * weight).sum(-1) / weight.sum(-1).clamp_min(1)
    return 0.5 * (cell_error.mean(-1) + region)
