import unittest

from PIL import Image, ImageChops

from src.data_tool.grid import render_grid


class RenderTests(unittest.TestCase):
    def test_moving_agent_only_changes_the_two_expected_cells(self):
        size = 28
        for style in ("original", "appearance"):
            with self.subTest(style=style):
                first = render_grid([(1, 3)], (2, 5), style, size)
                second = render_grid([(1, 3)], (5, 2), style, size)
                self.assertEqual(first.size, (168, 168))
                delta = ImageChops.difference(first, second)
                changed = set()
                for row in range(6):
                    for column in range(6):
                        bounds = (
                            column * size,
                            row * size,
                            (column + 1) * size,
                            (row + 1) * size,
                        )
                        if delta.crop(bounds).getbbox():
                            changed.add((row + 1, column + 1))
                self.assertEqual(changed, {(2, 5), (5, 2)})

    def test_styles_preserve_geometry_and_distinguish_objects_without_color(self):
        # Check the object silhouettes against a blank cell, independently of palette.
        size = 56
        masks = []
        for style in ("original", "appearance"):
            image = render_grid([(2, 2)], (2, 3), style, size)
            empty = image.crop((3 * size, size, 4 * size, 2 * size))
            wall = image.crop((size, size, 2 * size, 2 * size))
            agent = image.crop((2 * size, size, 3 * size, 2 * size))
            shapes = []
            for tile in (wall, agent):
                diff = ImageChops.difference(tile, empty).convert("L")
                shapes.append(diff.point(lambda value: 255 if value else 0))
            self.assertGreater(shapes[0].histogram()[255], 0)
            self.assertGreater(shapes[1].histogram()[255], 0)
            self.assertIsNotNone(ImageChops.difference(*shapes).getbbox())
            masks.append(tuple(shape.tobytes() for shape in shapes))
        self.assertEqual(masks[0], masks[1])
        self.assertNotEqual(
            render_grid([], (1, 1), "original").tobytes(),
            render_grid([], (1, 1), "appearance").tobytes(),
        )

    def test_deterministic_for_reordered_walls(self):
        walls = [(6, 1), (2, 3), (1, 1)]
        image = render_grid(walls, (3, 1))
        self.assertIsInstance(image, Image.Image)
        self.assertEqual(
            image.tobytes(), render_grid(reversed(walls), (3, 1)).tobytes()
        )

    def test_rejects_invalid_scene(self):
        with self.assertRaises(ValueError):
            render_grid([(2, 3)], (2, 3))
        with self.assertRaises(ValueError):
            render_grid([], (2, 3), "unknown")
        with self.assertRaises(ValueError):
            render_grid([], (2, 3), cell_size=1)


if __name__ == "__main__":
    unittest.main()
