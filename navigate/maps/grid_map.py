"""
grid_map.py
What:  The one map type that the planners, the map file and Gazebo share. A broken map can't exist.
Core:  parse_unit, neighbours, reachable, to_text, GridMap
Shell: none
"""

from collections import deque
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np

from core.schema import UNIT_PREFIX, UnitId

CLASS_BY_PREFIX = {prefix: asset_class for asset_class, prefix in UNIT_PREFIX.items()}


class MapError(ValueError):
    """A map broke a rule that every planner relies on."""


# TYPED
class Cell(NamedTuple):
    """One grid square. Row 0 is the top row, column 0 is the left column."""

    row: int
    col: int


UP, DOWN, LEFT, RIGHT = Cell(-1, 0), Cell(1, 0), Cell(0, -1), Cell(0, 1)
MOVES = (UP, DOWN, LEFT, RIGHT)


# TYPED
@dataclass(frozen=True)
class Asset:
    """One machine and the cell the robot stands in to inspect it."""

    unit: UnitId
    cell: Cell


def parse_unit(text: str) -> UnitId:
    """
    Purpose:    Turns "CNC-D" from a YAML file into the UnitId that Project A uses.
    Input:      text, str, "<prefix>-<letter>".
    Output:     UnitId.
    Complexity: O(1) time, O(1) memory.
    Hazards:    MapError on an unknown prefix. SchemaError (from core) on a bad letter.
    """
    prefix, _, letter = text.partition("-")
    # CONTRACT
    if prefix not in CLASS_BY_PREFIX:
        raise MapError(f"unknown unit {text!r}; prefixes are {sorted(CLASS_BY_PREFIX)}")
    return UnitId(CLASS_BY_PREFIX[prefix], letter)


def neighbours(cell: Cell) -> tuple[Cell, ...]:
    """
    Purpose:    The four squares the robot could try next, in one fixed order for every planner.
    Input:      cell, Cell.
    Output:     4 Cells, ordered up, down, left, right.
    Complexity: O(1) time, O(1) memory.
    Hazards:    Doesn't check bounds. A result can lie outside the map.
    """
    return tuple(Cell(cell.row + move.row, cell.col + move.col) for move in MOVES)


def reachable(free: np.ndarray, start: Cell) -> set[Cell]:
    """
    Purpose:    Proves that the robot can get to every machine (breadth-first search).
    Input:      free (size, size) bool, True = floor.
                start, Cell, a floor cell.
    Output:     set of every Cell that can be walked to from start, start included.
    Complexity: O(size^2) time, O(size^2) memory.
    Hazards:    Negative indices wrap around in NumPy, so bounds are checked before each lookup.
    """
    size = len(free)
    seen = {start}
    queue = deque([start])
    while queue:
        for cell in neighbours(queue.popleft()):
            inside = 0 <= cell.row < size and 0 <= cell.col < size
            if inside and free[cell] and cell not in seen:
                seen.add(cell)
                queue.append(cell)
    return seen


# TYPED
@dataclass(frozen=True, eq=False)
class GridMap:
    """
    A checked square map: free (size, size) bool with True = floor, the entry, the exit and the
    machines. Asset order matters: asset i is bit i of the planners' "visited" number.
    """

    free: np.ndarray
    entry: Cell
    exit: Cell
    assets: tuple[Asset, ...]

    def __post_init__(self) -> None:
        """
        Purpose:    Stops a broken map here, so no planner ever trains on one.
        Input:      the four fields above.
        Output:     None. free is replaced by a private read-only copy.
        Complexity: O(size^2) time, O(size^2) memory.
        Hazards:    MapError names the first broken rule. Writing to free later raises ValueError.
        """
        # CONTRACT
        if self.free.dtype != bool or self.free.shape != (len(self.free), len(self.free)):
            raise MapError(f"free must be a square bool grid, got {self.free.shape}")
        if not self.assets:
            raise MapError("a map needs at least one asset")
        free = self.free.copy()
        free.setflags(write=False)
        object.__setattr__(self, "free", free)

        cells = [asset.cell for asset in self.assets]
        units = [asset.unit for asset in self.assets]
        stops = [self.entry, self.exit, *cells]
        # NEGATIVE SPACE
        if len(set(stops)) != len(stops):
            raise MapError("entry, exit and assets must all be in different cells")
        if len(set(units)) != len(units):
            raise MapError("the same unit is on the map twice")
        if any(not (0 <= c.row < self.size and 0 <= c.col < self.size) for c in stops):
            raise MapError("entry, exit or an asset is outside the map")
        if any(not free[cell] for cell in stops):
            raise MapError("entry, exit or an asset is inside a wall")
        inner = np.zeros_like(free)
        inner[1:-1, 1:-1] = True
        gaps = {Cell(int(row), int(col)) for row, col in np.argwhere(free & ~inner)}
        if gaps != {self.entry, self.exit}:
            raise MapError("the outer wall may only open at the entry and the exit")
        cut_off = set(stops) - reachable(free, self.entry)
        if cut_off:
            raise MapError(f"the robot can't reach {sorted(cut_off)}")

    @property
    def size(self) -> int:
        """
        Purpose:    Cells per side, so no file ever hard-codes the legacy 10.
        Input:      none.
        Output:     int, cells.
        Complexity: O(1) time, O(1) memory.
        Hazards:    none.
        """
        return len(self.free)


def to_text(grid: GridMap) -> str:
    """
    Purpose:    Shows a map in the terminal and lets a test pin one exactly.
    Input:      grid, GridMap.
    Output:     str, one line per row: # wall, . floor, S entry, E exit, A asset.
    Complexity: O(size^2) time, O(size^2) memory.
    Hazards:    Every asset prints as A, so two maps that only swap machines look the same.
    """
    canvas = np.where(grid.free, ".", "#")
    for asset in grid.assets:
        canvas[asset.cell] = "A"
    canvas[grid.entry], canvas[grid.exit] = "S", "E"
    return "\n".join("".join(row) for row in canvas)
