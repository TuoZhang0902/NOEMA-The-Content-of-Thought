"""Original-only data must remain fixed, map-disjoint and correctly labeled."""

import json

import pytest

from src.data_tool.generate import generate_core, generate_pilot
from src.data_tool.validate import validate_core
from src.dataset import load_training_rows


def test_core_export_and_corruption_detection(tmp_path):
    extension = tmp_path / "extension_set"
    generate_pilot(extension, one_step=1, four_step=1)
    output = tmp_path / "core"
    meta = generate_core(output, extension, 8, 8, 8, axis_labels=True)
    audit = validate_core(output)
    assert audit["pngs"] == 120
    assert audit["excluded_extension_maps"] == 6
    inputs = []
    for condition in ("A_answer", "B_visual", "C_position"):
        rows = load_training_rows(output, condition, variants="original")
        inputs.append([r["input"] for r in rows])
    assert inputs[0] == inputs[1] == inputs[2]
    # Regeneration cannot silently overwrite a fixed dataset.
    with pytest.raises(FileExistsError):
        generate_core(output, extension, 8, 8, 8)
    replica = tmp_path / "replica"
    duplicate = generate_core(replica, extension, 8, 8, 8, axis_labels=True)
    assert duplicate == meta
    row = json.loads((output / "train.jsonl").read_text().splitlines()[0])
    (output / row["frames"][0]).write_bytes(b"broken PNG")
    with pytest.raises((ValueError, OSError)):
        validate_core(output)
