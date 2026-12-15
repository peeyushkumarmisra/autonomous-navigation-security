"""
generate.py
What:  Builds a random maze of any size from a seed. Same inputs, same map, every time.
Core:  inner_bounds, carve_spine, opens_room, grow_floor, place_assets, generate_map
Shell: none
"""

from collections.abc import Sequence
from enum import StrEnum

import numpy as np

from core.schema import UnitId
from navigate.maps.grid_map import (
    DOWN,
    LEFT,
    RIGHT,
    UP,
    Asset,
    Cell,
    GridMap,
    MapError,
    neighbours,
)


# TYPED
class MapStyle(StrEnum):
    """ROOMS grows open halls, as the legacy maze did. CORRIDORS keeps every path one cell wide."""

    ROOMS = "rooms"
    CORRIDORS = "corridors"


def inner_bounds(size: int) -> tuple[int, int]:
    """
    Purpose:    The area inside the outer wall, the only place floor may grow.
    Input:      size, int, cells per side.
    Output:     (first, last), the first and last inner row; the same for columns.
    Complexity: O(1) time, O(1) memory.
    Hazards:    MapError when the map is too small to hold a maze.
    """
    first = 1
    last = size - 1 - first
    # CONTRACT
    if last <= first:
        raise MapError(f"size {size} is too small for a maze")
    return first, last


def carve_spine(size: int, rng: np.random.Generator) -> list[Cell]:
    """
    Purpose:    One guaranteed way through: a random staircase from the top left to the bottom
                right. Everything else grows from it, so the maze can never be split in two.
    Input:      size, int, cells per side.
                rng, NumPy generator.
    Output:     list of Cells in walking order.
    Complexity: O(size) time, O(size) memory.
    Hazards:    Advances rng, so the order of calls is part of the seed's result.
    """
    first, last = inner_bounds(size)
    cell = Cell(first, first)
    spine = [cell]
    while cell != Cell(last, last):
        options = [
            move for move in (DOWN, RIGHT) if max(cell.row + move.row, cell.col + move.col) <= last
        ]
        move = options[rng.integers(len(options))]
        cell = Cell(cell.row + move.row, cell.col + move.col)
        spine.append(cell)
    return spine


def opens_room(cell: Cell, floor: set[Cell]) -> bool:
    """
    Purpose:    Tells a corridor from a room: would this cell complete a 2x2 block of floor?
    Input:      cell, Cell that may become floor.
                floor, set of Cells that already are.
    Output:     bool.
    Complexity: O(1) time, O(1) memory.
    Hazards:    none.
    """
    return any(
        {
            Cell(cell.row + vertical.row, cell.col),
            Cell(cell.row, cell.col + sideways.col),
            Cell(cell.row + vertical.row, cell.col + sideways.col),
        }
        <= floor
        for vertical in (UP, DOWN)
        for sideways in (LEFT, RIGHT)
    )


def grow_floor(
    spine: list[Cell], size: int, target: int, style: MapStyle, rng: np.random.Generator
) -> list[Cell]:
    """
    Purpose:    Adds side paths and dead ends, the part that makes a map hard to plan on.
    Input:      spine, list of Cells from carve_spine.
                size, int, cells per side.
                target, int, how many inner cells end up as floor.
                style, MapStyle.
                rng, NumPy generator.
    Output:     new list of target Cells: the spine first, then each added cell.
    Complexity: O(target^2) time, O(target) memory.
    Hazards:    MapError when target can't be met. Corridors fill up at about two thirds of the
                inner cells, because one more cell would always open a room.
    """
    first, last = inner_bounds(size)
    floor = list(spine)
    taken = set(spine)
    # CONTRACT
    if target < len(spine):
        raise MapError(f"the spine alone needs {len(spine)} floor cells, asked for {target}")
    while len(floor) < target:
        choices = []
        for base in floor:
            options = [
                cell
                for cell in neighbours(base)
                if first <= min(cell)
                and max(cell) <= last
                and cell not in taken
                and (style is MapStyle.ROOMS or not opens_room(cell, taken))
            ]
            if options:
                choices.append(options)
        # NEGATIVE SPACE
        if not choices:
            raise MapError(
                f"{style} on size {size} is full at {len(floor)} floor cells of {target}"
            )
        options = choices[rng.integers(len(choices))]
        cell = options[rng.integers(len(options))]
        floor.append(cell)
        taken.add(cell)
    return floor


def place_assets(
    floor: list[Cell], roster: Sequence[UnitId], rng: np.random.Generator
) -> tuple[Asset, ...]:
    """
    Purpose:    Gives every machine its own floor cell.
    Input:      floor, list of Cells.
                roster, the units to place, in "visited" bit order.
                rng, NumPy generator.
    Output:     tuple of Assets, same order as roster.
    Complexity: O(floor) time, O(floor) memory.
    Hazards:    MapError when there are more machines than floor cells.
    """
    # CONTRACT
    if len(roster) > len(floor):
        raise MapError(f"{len(roster)} assets don't fit on {len(floor)} floor cells")
    picks = rng.choice(len(floor), size=len(roster), replace=False)
    return tuple(Asset(unit, floor[pick]) for unit, pick in zip(roster, picks, strict=True))


def generate_map(
    style: MapStyle, size: int, seed: int, open_fraction: float, roster: Sequence[UnitId]
) -> GridMap:
    """
    Purpose:    The single source of maps, so every planner is compared on the same ones.
    Input:      style, MapStyle.
                size, int, cells per side.
                seed, int, 0 or more.
                open_fraction, float in (0, 1], share of inner cells that become floor.
                roster, the units to place.
    Output:     GridMap, already checked. Both styles grow from the same spine for one seed.
    Complexity: O(size^4) time, O(size^2) memory.
    Hazards:    MapError from any step. A different NumPy version may give other maps per seed.
    """
    rng = np.random.default_rng((size, seed))
    first, last = inner_bounds(size)
    target = round(open_fraction * (last - first + 1) ** 2)
    floor = grow_floor(carve_spine(size, rng), size, target, style, rng)
    entry, exit_ = Cell(0, first), Cell(size - 1, last)
    free = np.zeros((size, size), dtype=bool)
    rows, cols = zip(*floor, entry, exit_, strict=True)
    free[rows, cols] = True
    return GridMap(free, entry, exit_, place_assets(floor, roster, rng))
