"""Diagnostic labels, scoring, and pretrained/checkpoint inference contracts."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src.data_tool.generate import generate_pilot
from src.evaluate import build_cases
from src.evaluate import diagnose_main as main
from src.evaluate import summarize_diagnostics as summarize


class DiagnosticDataTests(unittest.TestCase):
    def test_reproducible_balanced_labels_match_simulator(self):
        from src.data_tool.grid import simulate

        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "dev"
            generate_pilot(root, one_step=8, four_step=0)
            cases = build_cases(root, families=8)
            self.assertEqual(cases, build_cases(root, families=8))
            targets = {
                (r["family_id"], r["variant"]): r
                for r in map(
                    json.loads, (root / "targets.jsonl").read_text().splitlines()
                )
            }
            for c in cases:
                t = targets[c["family_id"], c["variant"]]
                correct = c["choices"][c["answer_index"]]
                self.assertEqual(len({tuple(x) for x in c["choices"]}), 4)
                if c["task"] == "start_position":
                    self.assertEqual(correct, t["start"])
                elif c["task"] == "wall_identification":
                    self.assertIn(correct, t["walls"])
                    self.assertEqual(sum(x in t["walls"] for x in c["choices"]), 1)
                else:
                    trace = simulate(t["start"], [c["action"]], t["walls"])
                    self.assertEqual(tuple(correct), trace[0])
                c.update(prediction_index=c["answer_index"], correct=True)
            stats = summarize(cases)
            self.assertEqual(
                set(stats["by_task"]),
                {"start_position", "wall_identification", "one_step"},
            )
            for task, m in stats["by_task"].items():
                self.assertEqual(m["accuracy"], 1)
                n = 8 if task == "one_step" else 2
                self.assertEqual(m["answer_counts"], dict(A=n, B=n, C=n, D=n))
            cases[0].update(prediction_index=None, correct=False)
            self.assertEqual(
                summarize(cases)["by_task"][cases[0]["task"]]["invalid"], 1
            )

    def test_prepare_only_writes_cases_and_rejects_overwrite(self):
        import sys

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            generate_pilot(root / "dev", one_step=2, four_step=0)
            argv = [
                "diagnose_a",
                "--prepare-only",
                "--data-dir",
                str(root / "dev"),
                "--output-dir",
                str(root / "out"),
                "--families",
                "2",
            ]
            with patch.object(sys, "argv", argv):
                main()
            self.assertEqual(
                len((root / "out/cases.jsonl").read_text().splitlines()), 12
            )
            self.assertTrue(
                json.loads((root / "out/metadata.json").read_text())["prepared_only"]
            )
            self.assertFalse((root / "out/metrics.json").exists())
            with patch.object(sys, "argv", argv), self.assertRaises(SystemExit):
                main()


from importlib.util import find_spec

INSTALLED = all(find_spec(x) for x in ("torch", "transformers", "peft", "tokenizers"))


@unittest.skipUnless(INSTALLED, "Install training dependencies")
class DiagnosticModelTests(unittest.TestCase):
    def test_no_slot_inference_and_base_cli(self):
        import sys

        import torch
        from tiny_training_fixture import create_fixture

        from src.dataset import collate_prompts
        from src.evaluate import render_diagnostic_prompt as render_prompt
        from src.train import build_model, identify_base

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            create_fixture(root / "model")
            generate_pilot(root / "dev", one_step=2, four_step=0)
            spec = dict(
                base=identify_base(str(root / "model"), None),
                condition="A_answer",
                seed=1,
                rank=2,
                alpha=4,
                dtype="float32",
                gradient_checkpointing=False,
            )
            model, proc = build_model(spec, torch.device("cpu"))
            cases = build_cases(root / "dev", families=2)
            batch = collate_prompts(
                proc,
                root / "dev",
                [c["image"] for c in cases[:2]],
                [render_prompt(proc, c) for c in cases[:2]],
            )
            model.eval()
            with torch.no_grad():
                self.assertEqual(tuple(model(batch)["logits"].shape), (2, 4))
            with self.assertRaises(ValueError):
                model(batch, answer_index=torch.tensor([0, 0]))
            argv = [
                "diagnose_a",
                "--base",
                "--model",
                str(root / "model"),
                "--data-dir",
                str(root / "dev"),
                "--output-dir",
                str(root / "out"),
                "--families",
                "2",
                "--device",
                "cpu",
            ]
            with patch.object(sys, "argv", argv):
                main()
            stats = json.loads((root / "out/metrics.json").read_text())
            self.assertEqual(sum(x["total"] for x in stats["by_task"].values()), 12)
            self.assertEqual(sum(x["invalid"] for x in stats["by_task"].values()), 0)
