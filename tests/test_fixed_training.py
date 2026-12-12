"""Fixed-data training, resume, and historical checkpoint compatibility."""

import json
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import patch

INSTALLED = all(find_spec(x) for x in ("torch", "transformers", "peft", "tokenizers"))


@unittest.skipUnless(INSTALLED, "Install training dependencies")
class FixedTrainingTests(unittest.TestCase):
    def test_resume_preserves_weights_and_never_regenerates_data(self):
        import sys

        import torch
        from tiny_training_fixture import create_fixture

        from src import train
        from src.data_tool.generate import generate_pairs, generate_pilot
        from src.data_tool.validate import validate_fixed

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            create_fixture(root / "model")
            project = root / "project"
            meta = generate_pilot(
                project / "data/extension_set", one_step=0, four_step=2
            )
            (project / "data/train-v1").mkdir()
            (project / "data/train-v1/split_layouts.json").write_text(
                json.dumps(
                    dict(
                        training_originals_in_manifest_order=[],
                        development_layouts=[
                            h
                            for f in meta["families"]
                            for h in f["map_sha256"].values()
                        ],
                        unrendered_training_family_edits=[],
                    )
                )
            )
            data, _, _ = generate_pairs(project, root / "fixed-data", 2, 2, 42, set())
            self.assertEqual(validate_fixed(data)["records"], 12)
            before = {
                str(p.relative_to(data)): p.read_bytes()
                for p in data.rglob("*")
                if p.is_file()
            }

            def run(out, *extra):
                argv = [
                    "src.train",
                    "--data-dir",
                    str(data),
                    "--output-dir",
                    str(out),
                    "--model",
                    str(root / "model"),
                    "--device",
                    "cpu",
                    "--batch-size",
                    "2",
                    "--grad-accum",
                    "1",
                    "--epochs",
                    "2",
                    "--gradient-checkpointing",
                    *extra,
                ]
                with (
                    patch.object(sys, "argv", argv),
                    patch(
                        "src.data_tool.generate.generate_pairs",
                        side_effect=AssertionError("Training must not generate data"),
                    ),
                ):
                    train.main()

            run(root / "continuous")
            original = train.save_state
            interrupted = False

            def interrupt(*a, **kw):
                nonlocal interrupted
                original(*a, **kw)
                if a[-1] and not interrupted:
                    interrupted = True
                    raise RuntimeError("Simulated interruption after a completed epoch")

            with patch.object(train, "save_state", side_effect=interrupt):
                with self.assertRaisesRegex(RuntimeError, "Simulated interruption"):
                    run(root / "resumed")
            run(root / "resumed", "--resume")
            from src.evaluate import main as evaluate_main

            evaluate_main(
                [
                    "score",
                    "--checkpoint",
                    str(root / "resumed"),
                    "--data-dir",
                    str(data),
                    "--manifest",
                    "hold.jsonl",
                    "--variants",
                    "all",
                    "--output-dir",
                    str(root / "scores"),
                    "--device",
                    "cpu",
                ]
            )
            scored = json.loads((root / "scores/metrics.json").read_text())
            self.assertEqual(scored["overall"]["total"], 8)
            self.assertEqual(sum(scored["prediction_counts"].values()), 8)
            x = torch.load(root / "continuous/last.pt", weights_only=True)
            y = torch.load(root / "resumed/last.pt", weights_only=True)
            for name in x["weights"]:
                self.assertTrue(
                    torch.equal(x["weights"][name], y["weights"][name]), name
                )
            self.assertEqual([e["epoch"] for e in y["epoch_history"]], [1, 2])
            self.assertEqual(y["spec"]["variants"], ["original"])
            self.assertEqual(y["spec"]["n_examples"], 2)
            trained = [
                json.loads(line)
                for line in (root / "resumed/train-predictions.jsonl")
                .read_text()
                .splitlines()
            ]
            self.assertTrue(all(row["variant"] == "original" for row in trained))
            self.assertEqual(
                before,
                {
                    str(p.relative_to(data)): p.read_bytes()
                    for p in data.rglob("*")
                    if p.is_file()
                },
            )
            inp = json.loads((data / "train.jsonl").read_text().splitlines()[0])[
                "image"
            ]
            p = data / inp
            p.write_bytes(p.read_bytes() + b"changed")
            with patch.object(
                train,
                "build_model",
                side_effect=AssertionError("Reject before model load"),
            ):
                with self.assertRaisesRegex(ValueError, "same data"):
                    run(root / "resumed", "--resume")

    def test_historical_paired_a_checkpoint_is_readable(self):
        import torch
        from tiny_training_fixture import create_fixture

        from src.train import (
            build_model,
            identify_base,
            load_for_inference,
            trainable_parameters,
        )

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            create_fixture(root / "model")
            spec = dict(
                base=identify_base(str(root / "model"), None),
                condition="A_answer",
                seed=1,
                rank=2,
                alpha=4,
                dtype="float32",
                gradient_checkpointing=False,
            )
            model, _ = build_model(spec, torch.device("cpu"))
            state = dict(
                format="reasonspace-spatial-pilot-v2",
                spec=spec,
                width=32,
                spatial_rms=None,
                weights={k: v.detach() for k, v in trainable_parameters(model).items()},
            )
            torch.save(state, root / "weights.pt")
            restored, _ = load_for_inference(root / "weights.pt", "cpu")
            for k, v in trainable_parameters(restored).items():
                self.assertTrue(torch.equal(v, state["weights"][k]), k)

    def test_shared_trainer_accepts_all_objectives(self):
        import sys

        import torch
        from tiny_training_fixture import create_fixture
        from transformers import Qwen2VLImageProcessorPil

        from src import train
        from src.data_tool.generate import generate_pairs, generate_pilot

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            create_fixture(root / "model")
            Qwen2VLImageProcessorPil(
                size={"shortest_edge": 336**2, "longest_edge": 336**2}
            ).save_pretrained(root / "model")
            project = root / "project"
            generate_pilot(project / "data/extension_set", one_step=0, four_step=1)
            (project / "data/train-v1").mkdir()
            (project / "data/train-v1/split_layouts.json").write_text(
                json.dumps(
                    dict(
                        training_originals_in_manifest_order=[],
                        development_layouts=[],
                        unrendered_training_family_edits=[],
                    )
                )
            )
            data, _, _ = generate_pairs(project, root / "data", 1, 1, 2, set())
            for condition, target in [
                ("A_answer", "pooled"),
                ("B_visual", "pooled"),
                ("C_position", "pooled"),
                ("B_visual", "spatial"),
            ]:
                with self.subTest(condition=condition, target=target):
                    out = root / (condition + target)
                    argv = [
                        "src.train",
                        "--data-dir",
                        str(data),
                        "--output-dir",
                        str(out),
                        "--condition",
                        condition,
                        "--visual-target",
                        target,
                        "--variants",
                        "all",
                        "--spatial-width",
                        "2",
                        "--model",
                        str(root / "model"),
                        "--device",
                        "cpu",
                        "--epochs",
                        "1",
                        "--grad-accum",
                        "1",
                    ]
                    with patch.object(sys, "argv", argv):
                        train.main()
                    state = torch.load(out / "last.pt", weights_only=True)
                    self.assertTrue(
                        all(torch.isfinite(v).all() for v in state["weights"].values())
                    )
                    self.assertEqual(state["step"], 2)
