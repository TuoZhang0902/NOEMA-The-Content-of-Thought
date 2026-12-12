"""Extensions must be explicit; the current core trains and scores originals only."""

import json
import tempfile
import unittest
from pathlib import Path

from src.data_tool.generate import generate_pilot
from src.dataset import CONDITIONS, load_training_rows, parse_variants
from src.evaluate import load_dev_examples


class VariantScopeTests(unittest.TestCase):
    def test_filter_before_limit_and_share_examples_across_objectives(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            rows = []
            for family in ("first", "second"):
                for variant in ("relevant", "appearance", "original", "irrelevant"):
                    positions = (
                        [[4, 1]] * 4
                        if variant == "relevant"
                        else [[4, 1], [3, 1], [2, 1], [1, 1]]
                    )
                    rows.append(
                        dict(
                            family_id=family,
                            variant=variant,
                            image=f"{family}-{variant}.png",
                            actions=["up"] * 4,
                            choices=[[1, 1], [4, 1], [2, 1], [3, 1]],
                            answer_index=1 if variant == "relevant" else 0,
                            positions=positions,
                            frames=[f"{family}-{variant}-{i}.png" for i in range(4)],
                            start=[5, 1],
                            walls=[[3, 1]] if variant == "relevant" else [],
                        )
                    )
            (root / "train.jsonl").write_text(
                "".join(json.dumps(r) + "\n" for r in rows)
            )
            for condition in CONDITIONS:
                selected = load_training_rows(
                    root, condition, limit=1, variants="original"
                )
                self.assertEqual(
                    [(r["family_id"], r["variant"]) for r in selected],
                    [("first", "original")],
                )
                self.assertEqual(
                    len(load_training_rows(root, condition, variants="all")), 8
                )
            self.assertIsNone(parse_variants("all"))
            with self.assertRaises(ValueError):
                parse_variants("original,unknown")

    def test_original_development_selection_does_not_require_extension_answers(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "dev"
            generate_pilot(root, one_step=0, four_step=2)
            original = load_dev_examples(root, horizon=4, variants="original")
            self.assertEqual(len(original), 2)
            self.assertTrue(all(v == "original" for _, v, _ in original))
            self.assertEqual(len(load_dev_examples(root, horizon=4, variants="all")), 8)

            for name in ("inputs.jsonl", "targets.jsonl"):
                path = root / name
                records = [json.loads(line) for line in path.read_text().splitlines()]
                path.write_text(
                    "".join(
                        json.dumps(r) + "\n"
                        for r in records
                        if r["variant"] == "original"
                    )
                )
            self.assertEqual(
                len(load_dev_examples(root, horizon=4, variants="original")), 2
            )
            with self.assertRaises(ValueError):
                load_dev_examples(root, horizon=4, variants="all")
