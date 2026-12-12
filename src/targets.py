"""Optional intermediate visual supervision for condition B only.

The default target is a frozen Qwen vision-tower/post-merger feature, spatially
pooled for each of the four saved post-move PNGs. Targets are detached and cached
with weight/processor/data fingerprints. A does not build or use these targets.
SpatialTargets and slot_errors retain the optional spatial-delta variant;
the current core uses pooled targets unless explicitly configured otherwise."""

import hashlib
import io
import json
import os
import tempfile
from pathlib import Path

import torch
import transformers
from PIL import Image, ImageChops
from torch.nn import functional as F

from .coords import class_index


def _encoded(value):
    """Serialize cache-key fields deterministically as UTF-8 JSON bytes."""
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode()


def _weight_digest(vision):
    # Local checkpoints and small initialization-only models can share a revision
    # string. Hash the actual encoder and merger, but never the language model.
    """Hash the frozen vision encoder/merger weights for safe cache reuse."""
    digest = hashlib.sha256()
    for name, tensor in sorted(vision.state_dict().items()):
        digest.update(_encoded([name, str(tensor.dtype), list(tensor.shape)]))
        raw = tensor.detach().contiguous().view(-1).view(torch.uint8).cpu().numpy()
        digest.update(memoryview(raw))
    return digest.hexdigest()


def _encode_frames(vision, image_processor, pngs):
    """Encode saved PNGs into detached, pooled post-merger visual features."""
    device = next(vision.parameters()).device
    dtype = next(vision.parameters()).dtype
    images = []
    for png in pngs:
        with Image.open(io.BytesIO(png)) as image:
            images.append(image.convert("RGB"))
    batch = image_processor(images=images, return_tensors="pt")
    grid = batch["image_grid_thw"].to(device)
    pixels = batch["pixel_values"].to(device=device, dtype=dtype)
    output = vision(pixels, grid_thw=grid)
    merged = output if isinstance(output, torch.Tensor) else output.pooler_output
    lengths = (grid.prod(dim=-1) // vision.spatial_merge_size**2).tolist()
    return torch.stack(
        [tokens.float().mean(dim=0) for tokens in merged.split(lengths)]
    ).cpu()


def _one_cell_move(before, after):
    """Create a nearby agent-only image edit for target sensitivity checks."""
    if before.size != after.size:
        raise ValueError("The frame size changed within a training route")
    bounds = ImageChops.difference(before, after).getbbox()
    if bounds is None:
        return False
    # On the fixed map, the only changed pixels are the old and new agent rings.
    # Check that the changed region spans exactly two adjacent grid cells.
    left, top, right, bottom = bounds
    width, height = before.size
    dx = (right - 1) * 6 // width - left * 6 // width
    dy = (bottom - 1) * 6 // height - top * 6 // height
    if dx + dy != 1:
        raise ValueError(
            "Adjacent target frames must depict a one-cell or blocked move"
        )
    return True


@torch.no_grad()
def visual_target_sensitivity(data_dir, rows, targets):
    """Measure whether cached target features distinguish changed agent locations."""
    if targets.ndim != 3 or tuple(targets.shape[:2]) != (len(rows), 4):
        raise ValueError(
            "Sensitivity requires four target vectors for each training row"
        )
    groups = {"one_cell_move": [], "unchanged_frame": []}
    for row, features in zip(rows, targets):
        vectors = features.detach().cpu().double()
        norms = vectors.norm(dim=-1, keepdim=True)
        units = vectors / norms.clamp_min(torch.finfo(vectors.dtype).tiny)
        # Equivalent to 1 - cosine, retaining precision near coincident vectors.
        distances = 0.5 * (units[1:] - units[:-1]).square().sum(dim=-1)
        previous = None
        for step, frame in enumerate(row["target"]["frames"]):
            with Image.open(Path(data_dir) / frame) as image:
                current = image.convert("RGB")
            if previous is not None:
                group = (
                    "one_cell_move"
                    if _one_cell_move(previous, current)
                    else "unchanged_frame"
                )
                distance = (
                    distances[step - 1].item()
                    if norms[step - 1 : step + 1].all()
                    else None
                )
                groups[group].append(distance)
            previous = current

    result = {"metric": "1 - cosine", "step_pairs": [[1, 2], [2, 3], [3, 4]]}
    for name, values in groups.items():
        defined = torch.tensor(
            [v for v in values if v is not None], dtype=torch.float64
        )
        result[name] = {
            "pairs": len(values),
            "undefined_zero_norm": len(values) - len(defined),
            "mean": defined.mean().item() if len(defined) else None,
            "median": defined.quantile(0.5).item() if len(defined) else None,
            "max": defined.max().item() if len(defined) else None,
        }
    return result


@torch.no_grad()
# Default B objective: cached pooled visual features
def load_or_build_targets(
    backbone, processor, data_dir, rows, cache_path, identity, frame_batch_size=4
):
    """Return a CPU float tensor [examples, 4, merged_width] aligned to `rows`.

    Pass the Qwen conditional-generation backbone and its image processor. Cache
    reuse requires the same weights, processor settings, example order, and PNGs.
    Identical frames (including blocked moves) are encoded once per build.
    """
    if not rows or frame_batch_size < 1:
        raise ValueError("Provide training rows and a positive frame_batch_size")
    data_dir = Path(data_dir).resolve()
    cache_path = Path(cache_path)
    metadata = data_dir / "metadata.json"
    if (
        metadata.exists()
        and json.loads(metadata.read_text()).get("split", "train") != "train"
    ):
        raise ValueError("Visual supervision targets must come from the training split")

    vision = getattr(getattr(backbone, "model", None), "visual", None)
    if vision is None:
        vision = backbone.visual
    image_processor = processor.image_processor
    signature = hashlib.sha256(
        _encoded(
            {
                "version": 1,
                "site": "frozen_visual_merger_mean_spatial",
                "identity": identity,
                "transformers": transformers.__version__,
                "torch": str(torch.__version__),
                "backend": type(image_processor).__name__,
                "processor": json.loads(image_processor.to_json_string()),
                "vision_config": vision.config.to_dict(),
                "weights": _weight_digest(vision),
            }
        )
    )
    unique_pngs = []
    index_by_digest = {}
    order = []
    for row in rows:
        frames = row["target"]["frames"]
        if len(frames) != 4:
            raise ValueError(f"Expected four visual targets for {row['family_id']}")
        signature.update(_encoded(row))
        for frame in frames:
            relative = Path(frame)
            path = (data_dir / relative).resolve()
            if relative.is_absolute() or not path.is_relative_to(data_dir):
                raise ValueError(f"Target frame outside the dataset: {frame}")
            png = path.read_bytes()
            digest = hashlib.sha256(png).digest()
            signature.update(digest)
            if digest not in index_by_digest:
                index_by_digest[digest] = len(unique_pngs)
                unique_pngs.append(png)
            order.append(index_by_digest[digest])
    key = signature.hexdigest()
    shape = (len(rows), 4, vision.config.out_hidden_size)
    if cache_path.is_file():
        saved = torch.load(cache_path, map_location="cpu", weights_only=True)
        if saved["key"] == key:
            targets = saved["targets"]
            if (
                targets.shape != shape
                or targets.dtype != torch.float32
                or not targets.isfinite().all()
            ):
                raise ValueError(f"Invalid visual targets in {cache_path}")
            return targets

    was_training = vision.training
    vision.eval()
    try:
        blocks = []
        for offset in range(0, len(unique_pngs), frame_batch_size):
            blocks.append(
                _encode_frames(
                    vision,
                    image_processor,
                    unique_pngs[offset : offset + frame_batch_size],
                )
            )
        targets = torch.cat(blocks)[order].reshape(shape)
    finally:
        vision.train(was_training)
    if not targets.isfinite().all():
        raise ValueError(
            "The frozen vision encoder produced non-finite target features"
        )

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=cache_path.parent, delete=False) as tmp:
        tmp_path = Path(tmp.name)
    try:
        torch.save({"key": key, "targets": targets}, tmp_path)
        os.replace(tmp_path, cache_path)
    finally:
        tmp_path.unlink(missing_ok=True)
    return targets


# Optional extension: spatial feature-difference targets
class SpatialTargets:
    """Per-cell differences of projected unit features from a frozen Qwen tower."""

    def __init__(
        self, vision, image_processor, data_root, seed=7739, width=32, axis_labels=False
    ):
        """Configure a deterministic projection of frozen per-cell vision features."""
        self.vision, self.processor = vision, image_processor
        self.axis_labels = axis_labels
        self.root, self.width = Path(data_root), width
        d = vision.config.out_hidden_size
        if not 1 <= width <= d:
            raise ValueError("Projection width must fit the merged vision features")
        generator = torch.Generator(device="cpu").manual_seed(seed)
        matrix = torch.randn(d, width, generator=generator, dtype=torch.float32)
        self.projection = torch.linalg.qr(matrix, mode="reduced").Q.to(
            next(vision.parameters()).device
        )
        self.cache = {}

    @torch.no_grad()
    def _features(self, blobs):
        """Encode image bytes and project detached unit-normalized cell features."""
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
        if any(
            t != 1 or h != tokens * side or w != tokens * side
            for t, h, w in grid.tolist()
        ):
            raise ValueError(
                f"Expected a {tokens}x{tokens} post-merger token grid: {grid.tolist()}"
            )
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
        """Construct optional per-step feature-difference targets and focus masks from saved rows."""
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
                batch_ids = ids[i : i + 8]
                block = self._features([missing[k] for k in batch_ids])
                self.cache.update(zip(batch_ids, block.unbind(), strict=True))
        finally:
            self.vision.train(mode)
        delta = torch.stack(
            [
                torch.stack([self.cache[k] for k in seq[1:]]) - self.cache[seq[0]]
                for seq in keys
            ]
        )
        if not torch.isfinite(delta).all():
            raise ValueError("Nonfinite visual-change targets")
        return delta, focus


def slot_errors(pred, target, focus):
    """Half full-grid MSE and half start/current-cell MSE, equally per step."""
    if (
        pred.shape != target.shape
        or target.shape[:-1] != focus.shape
        or focus.dtype != torch.bool
    ):
        raise ValueError("Inconsistent prediction, target or focus shape")
    cell_error = (pred.float() - target.float()).square().mean(-1)
    weight = focus.float()
    region = (cell_error * weight).sum(-1) / weight.sum(-1).clamp_min(1)
    return 0.5 * (cell_error.mean(-1) + region)
