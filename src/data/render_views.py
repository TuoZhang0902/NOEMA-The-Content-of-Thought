"""Re-render selected development inputs using the saved simulator state."""
import json
from pathlib import Path

from .render import render_grid
from .validate import load_records


def render_labeled_views(dataset, destination, views):
    targets = load_records(dataset / "targets.jsonl")
    cell_size = json.loads((dataset / "metadata.json").read_text())["cell_size"]
    for family, variant, name in sorted(set(views)):
        path = destination / name
        if Path(name).is_absolute() or not path.resolve().is_relative_to(destination.resolve()):
            raise ValueError("Image path outside output directory")
        target = targets[family, variant]
        style = "appearance" if variant == "appearance" else "original"
        path.parent.mkdir(parents=True, exist_ok=True)
        render_grid(target["walls"], target["start"], style, cell_size, axis_labels=True).save(path)
