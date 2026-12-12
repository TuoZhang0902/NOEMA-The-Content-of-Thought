"""Offline grid simulation and image rendering; not used for optimizer updates.

Generation uses simulate and render_grid. Validation independently replays
moves and can rerender saved scenes. Optional development diagnostics may use
these helpers; ordinary training and fixed-manifest scoring read saved PNGs.
Shared coordinate validation/encoding lives in src.coords.
"""

from collections.abc import Iterable

from PIL import Image, ImageDraw, ImageFont

from ..coords import SIZE, Cell, _cell, class_index

_DELTAS = {"up": (-1, 0), "down": (1, 0), "left": (0, -1), "right": (0, 1)}


def simulate(
    start: Cell, actions: Iterable[str], walls: Iterable[Cell]
) -> tuple[Cell, ...]:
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


_PALETTES = {
    "original": ("#F9FAF7", "#ADB6BB", "#334155", "#C13616"),
    "appearance": ("#13283A", "#647F8D", "#E9D7B2", "#4BD6C8"),
}


def render_grid(
    walls: Iterable[Cell],
    position: Cell,
    style: str = "original",
    cell_size: int = 56,
    axis_labels: bool = False,
) -> Image.Image:
    """Draw the initial or intermediate state. Coordinates are (row, column), from 1."""
    if style not in _PALETTES:
        raise ValueError(f"unknown development rendering style: {style!r}")
    if type(cell_size) is not int or cell_size < 12:
        raise ValueError("cell_size must be an integer of at least 12 pixels")
    class_index(position)
    wall_cells = list(walls)
    for wall in wall_cells:
        class_index(wall)
        if tuple(wall) == tuple(position):
            raise ValueError("the agent cannot occupy a wall")

    background, grid, wall_color, agent_color = _PALETTES[style]
    side = 6 * cell_size
    image = Image.new("RGB", (side, side), background)
    draw = ImageDraw.Draw(image)
    line = max(1, cell_size // 25)
    for i in range(1, 6):
        edge = i * cell_size
        draw.line((edge, 0, edge, side - 1), fill=grid, width=line)
        draw.line((0, edge, side - 1, edge), fill=grid, width=line)
    draw.rectangle((0, 0, side - 1, side - 1), outline=grid, width=line)

    margin = max(2, cell_size // 8)
    for row, column in wall_cells:
        x, y = (column - 1) * cell_size, (row - 1) * cell_size
        left, top = x + margin, y + margin
        right, bottom = x + cell_size - 1 - margin, y + cell_size - 1 - margin
        mid_x, mid_y = x + cell_size // 2, y + cell_size // 2
        draw.rectangle((left, top, right, bottom), fill=wall_color)
        draw.line((left, mid_y, right, mid_y), fill=background, width=line)
        draw.line((mid_x, top, mid_x, mid_y), fill=background, width=line)

    row, column = position
    x = (column - 1) * cell_size + cell_size // 2
    y = (row - 1) * cell_size + cell_size // 2
    radius = cell_size // 3
    hole = max(1, cell_size // 8)
    draw.ellipse((x - radius, y - radius, x + radius, y + radius), fill=agent_color)
    draw.ellipse((x - hole, y - hole, x + hole, y + hole), fill=background)
    if axis_labels:
        border = max(12, cell_size // 2)
        labeled = Image.new("RGB", (side + border, side + border), "white")
        labeled.paste(image, (border, border))
        draw = ImageDraw.Draw(labeled)
        font = ImageFont.load_default(size=max(10, border * 3 // 4))
        for index in range(6):
            center = border + index * cell_size + cell_size // 2
            for point in ((center, border // 2), (border // 2, center)):
                draw.text(point, str(index + 1), font=font, anchor="mm", fill="black")
        return labeled
    return image
