"""Pure coordinate helpers shared by dataset loading and position supervision.

Coordinates are one-based (row, column) on a 6x6 board. class_index encodes a
coordinate as a zero-based row-major class in 0..35. This module has no image,
simulation, model, or dataset-generation dependencies.
"""

Cell = tuple[int, int]


SIZE = 6


CELLS: tuple[Cell, ...] = tuple(
    (row, col) for row in range(1, SIZE + 1) for col in range(1, SIZE + 1)
)


def _cell(value: Cell) -> Cell:
    # JSON records use lists, while generated maps use tuples.
    """Validate and return a one-based grid coordinate without changing its value."""
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ValueError(f"Expected a (row, column) pair, got {value!r}")
    row, col = value
    if type(row) is not int or type(col) is not int:
        raise ValueError(f"Cell coordinates must be integers, got {value!r}")
    if not (1 <= row <= SIZE and 1 <= col <= SIZE):
        raise ValueError(f"Cell outside the {SIZE} by {SIZE} map: {value!r}")
    return row, col


def class_index(cell: Cell) -> int:
    """Encode a one-based cell as a zero-based row-major position class."""
    row, col = _cell(cell)
    return SIZE * (row - 1) + col - 1
