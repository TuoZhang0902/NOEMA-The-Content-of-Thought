import unittest

from src.coords import CELLS, class_index
from src.data_tool.grid import simulate


class GridTests(unittest.TestCase):
    def test_hand_checked_wall_edits(self):
        actions = ["right", "right", "down", "left"]
        original = simulate((2, 2), actions, [(2, 4), (6, 5)])
        relevant = simulate((2, 2), actions, [(6, 6), (6, 5)])
        irrelevant = simulate((2, 2), actions, [(2, 4), (1, 1)])

        self.assertEqual(original, ((2, 3), (2, 3), (3, 3), (3, 2)))
        self.assertEqual(relevant, ((2, 3), (2, 4), (3, 4), (3, 3)))
        self.assertEqual(irrelevant, original)

    def test_blocked_boundaries_and_legal_moves_away(self):
        self.assertEqual(
            simulate((1, 1), ["up", "left", "down", "right"], []),
            ((1, 1), (1, 1), (2, 1), (2, 2)),
        )
        self.assertEqual(
            simulate((6, 6), ["down", "right", "up", "left"], []),
            ((6, 6), (6, 6), (5, 6), (5, 5)),
        )

    def test_single_and_empty_trajectories(self):
        self.assertEqual(simulate([2, 2], ["up"], [[1, 2]]), ((2, 2),))
        self.assertEqual(simulate((2, 2), [], []), ())

    def test_class_indices_match_all_36_cells(self):
        self.assertEqual(CELLS[:2], ((1, 1), (1, 2)))
        self.assertEqual(CELLS[6], (2, 1))
        self.assertEqual(CELLS[-1], (6, 6))
        self.assertEqual([class_index(cell) for cell in CELLS], list(range(36)))

    def test_invalid_positions(self):
        for cell in [(0, 1), (1, 7), (1,), (False, 1), [1, 1.0], "11"]:
            with self.subTest(cell=cell):
                with self.assertRaises(ValueError):
                    class_index(cell)
                with self.assertRaises(ValueError):
                    simulate(cell, [], [])
                with self.assertRaises(ValueError):
                    simulate((2, 2), [], [cell])
        with self.assertRaises(ValueError):
            simulate((2, 2), [], [(2, 2)])

    def test_unknown_actions(self):
        for actions in [["spin"], ["up", None], [[]], "up"]:
            with self.subTest(actions=actions), self.assertRaises(ValueError):
                simulate((2, 2), actions, [])


if __name__ == "__main__":
    unittest.main()
