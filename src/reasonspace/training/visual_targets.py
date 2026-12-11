"""Frozen, post-merger image targets for the four movement slots in condition B."""

import hashlib
import io
import json
import os
from pathlib import Path
import tempfile

from PIL import Image, ImageChops
import torch
import transformers


def _encoded(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode()


def _weight_digest(vision):
    # Local checkpoints and small initialization-only models can share a revision
    # string. Hash the actual encoder and merger, but never the language model.
    digest = hashlib.sha256()
    for name, tensor in sorted(vision.state_dict().items()):
        digest.update(_encoded([name, str(tensor.dtype), list(tensor.shape)]))
        raw = tensor.detach().contiguous().view(-1).view(torch.uint8).cpu().numpy()
        digest.update(memoryview(raw))
    return digest.hexdigest()


def _encode_frames(vision, image_processor, pngs):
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
    return torch.stack([tokens.float().mean(dim=0) for tokens in merged.split(lengths)]).cpu()


def _one_cell_move(before, after):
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
        raise ValueError("Adjacent target frames must depict a one-cell or blocked move")
    return True


@torch.no_grad()
def visual_target_sensitivity(data_dir, rows, targets):
    """Measure changes between slots 1→2, 2→3 and 3→4 on each fixed training map."""
    if targets.ndim != 3 or tuple(targets.shape[:2]) != (len(rows), 4):
        raise ValueError("Sensitivity requires four target vectors for each training row")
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
                group = "one_cell_move" if _one_cell_move(previous, current) else "unchanged_frame"
                distance = distances[step - 1].item() if norms[step - 1:step + 1].all() else None
                groups[group].append(distance)
            previous = current

    result = {"metric": "1 - cosine", "step_pairs": [[1, 2], [2, 3], [3, 4]]}
    for name, values in groups.items():
        defined = torch.tensor([v for v in values if v is not None], dtype=torch.float64)
        result[name] = {
            "pairs": len(values), "undefined_zero_norm": len(values) - len(defined),
            "mean": defined.mean().item() if len(defined) else None,
            "median": defined.quantile(0.5).item() if len(defined) else None,
            "max": defined.max().item() if len(defined) else None,
        }
    return result


@torch.no_grad()
def load_or_build_targets(backbone, processor, data_dir, rows, cache_path, identity,
                          frame_batch_size=4):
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
    if metadata.exists() and json.loads(metadata.read_text())["split"] != "train":
        raise ValueError("Visual supervision targets must come from the training split")

    vision = getattr(getattr(backbone, "model", None), "visual", None)
    if vision is None:
        vision = backbone.visual
    image_processor = processor.image_processor
    signature = hashlib.sha256(_encoded({
        "version": 1, "site": "frozen_visual_merger_mean_spatial",
        "identity": identity, "transformers": transformers.__version__,
        "torch": str(torch.__version__), "backend": type(image_processor).__name__,
        "processor": json.loads(image_processor.to_json_string()),
        "vision_config": vision.config.to_dict(), "weights": _weight_digest(vision),
    }))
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
            if targets.shape != shape or targets.dtype != torch.float32 or not targets.isfinite().all():
                raise ValueError(f"Invalid visual targets in {cache_path}")
            return targets

    was_training = vision.training
    vision.eval()
    try:
        blocks = []
        for offset in range(0, len(unique_pngs), frame_batch_size):
            blocks.append(_encode_frames(vision, image_processor,
                                         unique_pngs[offset:offset + frame_batch_size]))
        targets = torch.cat(blocks)[order].reshape(shape)
    finally:
        vision.train(was_training)
    if not targets.isfinite().all():
        raise ValueError("The frozen vision encoder produced non-finite target features")

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=cache_path.parent, delete=False) as tmp:
        tmp_path = Path(tmp.name)
    try:
        torch.save({"key": key, "targets": targets}, tmp_path)
        os.replace(tmp_path, cache_path)
    finally:
        tmp_path.unlink(missing_ok=True)
    return targets
