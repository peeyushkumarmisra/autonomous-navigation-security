"""
test_stress.py
What:  Proves that the blocked cell is on the planner's own route and the map can still be solved.
Core:  every test
Shell: none; load_params reads the real params.yaml once
"""

import numpy as np
import pytest

from navigate.fakes import tiny_world
from navigate.maps.generate import MapStyle, generate_map
from navigate.maps.grid_map import Cell
from navigate.params import load_params
from navigate.route import best_order
from navigate.stress import block_one_cell
from navigate.world import Ending, World

PARAMS = load_params()
MAPS = PARAMS.maps


@pytest.mark.parametrize("seed", MAPS.seeds)
def test_one_cell_of_the_route_is_blocked(seed):
    """Purpose: blocking a cell the planner never uses would prove nothing."""
    grid = generate_map(MapStyle.ROOMS, MAPS.sizes[0], seed, MAPS.open_fraction, MAPS.roster)
    world = World(grid, PARAMS.world)
    trip = best_order(world)
    harder = block_one_cell(world, trip, seed)
    changed = [Cell(*map(int, cell)) for cell in np.argwhere(grid.free != harder.grid.free)]
    assert len(changed) == 1
    assert changed[0] in trip.cells
    assert not harder.grid.free[changed[0]]
    assert best_order(harder).ending is Ending.EXIT
    assert block_one_cell(world, trip, seed).grid.free.tolist() == harder.grid.free.tolist()


def test_map_without_a_way_around_is_left_alone():
    """Purpose: a map nobody can solve says nothing about a planner."""
    world = tiny_world()
    assert block_one_cell(world, best_order(world), 0) is None
