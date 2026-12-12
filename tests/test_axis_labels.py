import json
from importlib.util import find_spec
from unittest.mock import patch

import pytest
from PIL import Image, ImageChops

from src import evaluate as diagnose_a
from src.data_tool.generate import generate_pilot
from src.data_tool.grid import render_grid


@pytest.mark.parametrize("size", [12, 56])
@pytest.mark.parametrize("style", ["original", "appearance"])
def test_axes_keep_grid_pixels_and_label_all_six_cells(size, style):
    grid = render_grid([(3, 1)], (4, 2), style, size)
    labeled = render_grid([(3, 1)], (4, 2), style, size, axis_labels=True)
    side = grid.width
    border = labeled.width - side
    assert border > 0
    assert (
        labeled.crop((border, border, labeled.width, labeled.height)).tobytes()
        == grid.tobytes()
    )
    digits = set()
    for i in range(6):
        edge = border + i * size
        top = labeled.crop((edge, 0, edge + size, border)).convert("L")
        left = labeled.crop((0, edge, border, edge + size)).convert("L")
        assert top.getextrema() == left.getextrema()
        darkest, lightest = top.getextrema()
        assert darkest < 48 and lightest == 255
        digits.add(top.tobytes())
    assert len(digits) == 6


def test_diagnose_axis_flag_uses_only_selected_rerendered_view(tmp_path):
    dev, out = tmp_path / "dev", tmp_path / "out"
    generate_pilot(dev, one_step=2, four_step=0, cell_size=28)
    argv = [
        "diagnose",
        "--data-dir",
        str(dev),
        "--output-dir",
        str(out),
        "--axis-labels",
        "--prepare-only",
        "--families",
        "1",
        "--variant",
        "appearance",
    ]
    with patch("sys.argv", argv):
        diagnose_a.diagnose_main()
    cases = [
        json.loads(line) for line in (out / "cases.jsonl").read_text().splitlines()
    ]
    assert len(cases) == 6
    path = cases[0]["image"]
    assert list(out.rglob("*.png")) == [out / path]
    with Image.open(out / path) as labeled, Image.open(dev / path) as original:
        assert labeled.size == (182, 182)
        assert not ImageChops.difference(
            labeled.crop((14, 14, 182, 182)), original
        ).getbbox()
    assert json.loads((out / "metadata.json").read_text())["axis_labels"]


def test_labeled_splits_cover_intermediate_frames_and_official_views(tmp_path):
    pytest.importorskip("torch")
    from src.data_tool.generate import generate_pairs as make_splits

    dev = tmp_path / "data/extension_set"
    generate_pilot(dev, one_step=1, four_step=1, cell_size=28)
    prior = tmp_path / "data/train-v1/split_layouts.json"
    prior.parent.mkdir()
    prior.write_text(
        json.dumps(
            dict(
                training_originals_in_manifest_order=[],
                development_layouts=[],
                unrendered_training_family_edits=[],
            )
        )
    )
    out = tmp_path / "paired"
    root, splits, _ = make_splits(tmp_path, out, 1, 1, 42, set(), axis_labels=True)
    for rows in splits.values():
        for row in rows:
            for name in [row["image"], *row["frames"]]:
                with Image.open(root / name) as image:
                    assert image.size == (364, 364)
    official = list((root / "official_h4").rglob("*.png"))
    assert len(official) == 4
    for path in official:
        with Image.open(path) as image:
            assert image.size == (182, 182)
    with pytest.raises(ValueError, match="configuration"):
        make_splits(tmp_path, out, 1, 1, 42, set())


def test_training_cli_flags():
    from src.train import parse_args

    argv = ["--data-dir", "data", "--output-dir", "out"]
    defaults = parse_args(argv)
    assert (defaults.rank, defaults.lora_targets) == (8, ["q_proj", "v_proj"])
    targets = ["q_proj", "k_proj", "v_proj", "o_proj"]
    args = parse_args(argv + ["--rank", "16", "--lora-targets", ",".join(targets)])
    assert (args.rank, args.lora_targets) == (16, targets)
    for invalid in (["--rank", "0"], ["--lora-targets", "q_proj,"]):
        with pytest.raises(SystemExit):
            parse_args(argv + invalid)


@pytest.mark.skipif(
    not all(find_spec(m) for m in ("transformers", "peft", "torch", "tokenizers")),
    reason="Requires the training stack",
)
def test_custom_adapters_in_training_model(tmp_path):
    import torch
    from tiny_training_fixture import create_fixture

    from src.train import build_model, identify_base

    targets = ["q_proj", "k_proj", "v_proj", "o_proj"]
    create_fixture(tmp_path / "model")
    spec = dict(
        base=identify_base(str(tmp_path / "model"), None),
        condition="A_answer",
        seed=1,
        rank=16,
        lora_targets=targets,
        alpha=16,
        dtype="float32",
        gradient_checkpointing=False,
    )
    model, _ = build_model(spec, torch.device("cpu"))
    adapters = {
        name.split(".")[-1]: module
        for name, module in model.named_modules()
        if hasattr(module, "lora_A")
    }
    assert set(adapters) == set(targets)
    assert all(
        module.lora_A["default"].out_features == 16 for module in adapters.values()
    )
