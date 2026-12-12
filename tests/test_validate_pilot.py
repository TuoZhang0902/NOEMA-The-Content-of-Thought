import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image

from src.data_tool.generate import generate_pilot
from src.data_tool.validate import validate_pilot


class PilotValidationTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "pilot"
        generate_pilot(self.root, one_step=1, four_step=1, cell_size=16)

    def mutate_first_record(self, filename, update):
        path = self.root / filename
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        update(rows[0])
        path.write_text("".join(json.dumps(row) + "\n" for row in rows))

    def test_complete_export(self):
        self.assertEqual(
            validate_pilot(self.root),
            {"families": 2, "views": 8, "maps": 6, "pngs_checked": 28},
        )

    def test_answer_leakage(self):
        self.mutate_first_record("inputs.jsonl", lambda row: row.update(answer_index=1))
        with self.assertRaisesRegex(ValueError, "Inference fields"):
            validate_pilot(self.root)

    def test_incorrect_answer(self):
        self.mutate_first_record(
            "targets.jsonl",
            lambda row: row.update(answer_index=(row["answer_index"] + 1) % 4),
        )
        with self.assertRaisesRegex(ValueError, "Incorrect candidate"):
            validate_pilot(self.root)

    def test_incorrect_pixels(self):
        first = json.loads((self.root / "inputs.jsonl").read_text().splitlines()[0])
        Image.new("RGB", (96, 96)).save(self.root / first["image"])
        with self.assertRaisesRegex(ValueError, "Incorrect scene"):
            validate_pilot(self.root)


if __name__ == "__main__":
    unittest.main()
