"""Deterministic transitions for a 6 by 6 ReasonSpace map."""

from collections.abc import Iterable


Cell = tuple[int, int]
SIZE = 6
CELLS: tuple[Cell, ...] = tuple(
    (row, col) for row in range(1, SIZE + 1) for col in range(1, SIZE + 1)
)
_DELTAS = {"up": (-1, 0), "down": (1, 0), "left": (0, -1), "right": (0, 1)}


def _cell(value: Cell) -> Cell:
    # JSON records use lists, while generated maps use tuples.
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


def simulate(start: Cell, actions: Iterable[str], walls: Iterable[Cell]) -> tuple[Cell, ...]:
    """Return the position after each action, including repeated blocked positions."""
    position = _cell(start)
    obstacles = {_cell(wall) for wall in walls}
    if position in obstacles:
        raise ValueError(f"The start cell {position} contains a wall")
    if isinstance(actions, (str, bytes)):
        raise ValueError("Expected a sequence of move names")

    trace = []
    for action in actions:
        if not isinstance(action, str) or action not in _DELTAS:
            raise ValueError(f"Unknown grid action: {action!r}")
        dr, dc = _DELTAS[action]
        row, col = position[0] + dr, position[1] + dc
        destination = (row, col)
        if 1 <= row <= SIZE and 1 <= col <= SIZE and destination not in obstacles:
            position = destination
        trace.append(position)
    return tuple(trace)
