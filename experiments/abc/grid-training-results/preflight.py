import json, os, tempfile
from pathlib import Path
from PIL import Image
import torch
from v2_data import make_splits, SpatialTargets, slot_errors
from v2_pilot import extra_hashes, v2_model

base = Path(os.environ["RS_JOB"])
project = Path(os.environ["RS_PROJECT"])
previous = extra_hashes([Path(os.environ["RS_PREV"])])
if not torch.cuda.is_available() or "A100" not in torch.cuda.get_device_name(0):
    raise RuntimeError("Expected the rented A100")
with tempfile.TemporaryDirectory(dir=base) as td:
    root, splits, _ = make_splits(project, Path(td), 4, 4, 512701, previous)
    assert (len(splits["train"]), len(splits["hold"])) == (8, 16)
    for original, edited in zip(splits["train"][::2], splits["train"][1::2]):
        assert original["family_id"] == edited["family_id"]
        assert original["actions"] == edited["actions"] and original["choices"] == edited["choices"]
        assert original["answer_index"] != edited["answer_index"]
        with Image.open(root / original["image"]) as img:
            assert img.size == (336,336)
    spec = json.loads((project/"outputs/runs/full/B_visual/run.json").read_text())["spec"]
    model, processor = v2_model(dict(spec, gradient_checkpointing=False), torch.device("cuda"), 32)
    encoder = SpatialTargets(model.visual, processor.image_processor, root, seed=120789, width=32)
    delta, mask = encoder.build(splits["train"][:2])
    assert delta.shape == (2,4,36,32) and torch.isfinite(delta).all()
    assert slot_errors(delta, delta, mask).max().item() == 0
    assert slot_errors(torch.zeros_like(delta), delta, mask).mean().item() > 0
print("Input pairs and spatial targets verified on", torch.cuda.get_device_name(0), flush=True)
