import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src.data_tool.generate import generate_pilot


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


class PilotDatasetTests(unittest.TestCase):
    def test_development_family_and_target_separation(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "release"
            meta = generate_pilot(output, one_step=3, four_step=3, cell_size=12)
            self.assertEqual(meta["n_unique_wall_maps"], 18)
            self.assertEqual(meta["split"], "development_pilot")
            rows = read_jsonl(output / "inputs.jsonl")
            labels = read_jsonl(output / "targets.jsonl")
            self.assertEqual(len(rows), 24)
            self.assertEqual(len(labels), len(rows))
            for offset in range(0, len(rows), 4):
                group = rows[offset : offset + 4]
                targets = labels[offset : offset + 4]
                base, relevant, irrelevant, appearance = targets
                horizon = group[0]["horizon"]
                self.assertEqual(
                    [row["variant"] for row in group],
                    ["original", "relevant", "irrelevant", "appearance"],
                )
                self.assertNotEqual(relevant["positions"][-1], base["positions"][-1])
                self.assertEqual(irrelevant["positions"], base["positions"])
                self.assertEqual(appearance["positions"], base["positions"])
                self.assertEqual(appearance["walls"], base["walls"])
                self.assertNotEqual(
                    (output / group[3]["image"]).read_bytes(),
                    (output / group[0]["image"]).read_bytes(),
                )
                base_walls = set(map(tuple, base["walls"]))
                for edited in (relevant, irrelevant):
                    edited_walls = set(map(tuple, edited["walls"]))
                    self.assertEqual(len(base_walls - edited_walls), 1)
                    self.assertEqual(len(edited_walls - base_walls), 1)
                for view, target in zip(group, targets):
                    self.assertEqual(
                        set(view),
                        {
                            "image",
                            "horizon",
                            "actions",
                            "choices",
                            "family_id",
                            "variant",
                        },
                    )
                    self.assertEqual(view["family_id"], target["family_id"])
                    self.assertEqual(view["variant"], target["variant"])
                    self.assertEqual(view["choices"], group[0]["choices"])
                    self.assertEqual(view["actions"], group[0]["actions"])
                    self.assertEqual(
                        view["choices"][target["answer_index"]], target["positions"][-1]
                    )
                    self.assertEqual(len(set(map(tuple, view["choices"]))), 4)
                    self.assertEqual(len(target["positions"]), horizon)
                    self.assertEqual(len(target["frames"]), horizon)
                    for image_path in [view["image"], *target["frames"]]:
                        self.assertTrue((output / image_path).is_file())
            for stats in meta["by_horizon"].values():
                self.assertEqual(
                    stats["accepted"] + sum(stats["rejections"].values()),
                    stats["attempts"],
                )
                for counts in stats["answer_letters"].values():
                    self.assertEqual(sum(counts.values()), stats["accepted"])

    def test_seed_reproduces_all_serialized_bytes(self):
        with tempfile.TemporaryDirectory() as tmp:
            first, second = (Path(tmp) / folder for folder in ("a", "b"))
            for path in (first, second):
                generate_pilot(path, 1, 1, 73, 12)
            first_files = {
                p.relative_to(first): p.read_bytes()
                for p in first.rglob("*")
                if p.is_file()
            }
            second_files = {
                p.relative_to(second): p.read_bytes()
                for p in second.rglob("*")
                if p.is_file()
            }
            self.assertEqual(first_files, second_files)

    def test_failure_leaves_no_partial_pilot(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "release"
            with patch(
                "src.data_tool.generate.render_grid",
                side_effect=RuntimeError("render failed"),
            ):
                with self.assertRaisesRegex(RuntimeError, "render failed"):
                    generate_pilot(output, 1, 0, cell_size=12)
            self.assertEqual(list(Path(tmp).iterdir()), [])
            output.mkdir()
            with self.assertRaises(FileExistsError):
                generate_pilot(output, 1, 0, cell_size=12)


if __name__ == "__main__":
    unittest.main()
