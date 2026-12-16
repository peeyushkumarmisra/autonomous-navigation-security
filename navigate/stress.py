"""
stress.py
What:  Makes a map harder after the practice is over: closes one cell on the planner's own route.
Core:  block_one_cell
Shell: none
"""

import random

from navigate.maps.grid_map import GridMap, MapError
from navigate.trip import Trip
from navigate.world import World


def block_one_cell(world: World, trip: Trip, seed: int) -> World | None:
    """
    Purpose:    Asks "what if a pallet stands in the way?". The cell is always one the planner
                wants to use, so every planner is tested where it hurts.
    Input:      world, World the planner knows.
                trip, Trip it makes there.
                seed, int, picks the cell.
    Output:     a new World with one more wall, or None when closing any cell of the route would
                cut a machine off.
    Complexity: O(route * size^2) time, O(size^2) memory.
    Hazards:    Corridors have few ways around, so None happens there.
    """
    grid = world.grid
    keep = {grid.entry, grid.exit, *(asset.cell for asset in grid.assets)}
    options = sorted(set(trip.cells) - keep)
    random.Random(seed).shuffle(options)
    for cell in options:
        free = grid.free.copy()
        free[cell] = False
        try:
            return World(GridMap(free, grid.entry, grid.exit, grid.assets), world.rules)
        except MapError:
            continue
    return None
