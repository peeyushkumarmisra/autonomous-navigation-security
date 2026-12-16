"""
test_route.py
What:  Proves that best_order really is the best score, and that both planners finish the job.
Core:  every test
Shell: none; load_params reads the real params.yaml once
"""

from dataclasses import replace
from itertools import permutations, product

import pytest

from navigate.fakes import tiny_world
from navigate.maps.generate import MapStyle, generate_map
from navigate.maps.grid_map import Cell
from navigate.params import load_params
from navigate.route import best_order, nearest_first, walk_through
from navigate.world import Ending, World

PARAMS = load_params()
MAPS = PARAMS.maps
ALL_MAPS = list(product(MAPS.styles, MAPS.sizes, MAPS.seeds))
FEW = 5


@pytest.mark.parametrize("style", MapStyle)
@pytest.mark.parametrize("seed", MAPS.seeds)
def test_no_other_order_is_shorter(style, seed):
    """Purpose: "100%" in the report means the best possible, so it is checked the hard way."""
    grid = generate_map(style, MAPS.sizes[0], seed, MAPS.open_fraction, MAPS.roster)
    world = World(replace(grid, assets=grid.assets[:FEW]), PARAMS.world)
    orders = permutations(asset.cell for asset in world.grid.assets)
    shortest = min(walk_through(world, [*order, grid.exit]).moves for order in orders)
    assert best_order(world).moves == shortest


@pytest.mark.parametrize(("style", "size", "seed"), ALL_MAPS)
def test_search_planners_visit_everything_and_get_out(style, size, seed):
    """Purpose: they are the baseline for every learner, so they may never fail."""
    grid = generate_map(style, size, seed, MAPS.open_fraction, MAPS.roster)
    world = World(grid, PARAMS.world)
    best, near = best_order(world), nearest_first(world)
    for trip in (best, near):
        assert trip.ending is Ending.EXIT
        assert trip.machines == len(grid.assets)
        assert trip.bumps == 0
    assert best.moves <= near.moves
    assert best.reward >= near.reward


def test_best_trip_by_hand():
    """Purpose: one case small enough to check with a pencil."""
    trip = best_order(tiny_world())
    assert (trip.moves, trip.reward) == (6, -1 + 50 - 1 + 50 - 1 + 499)


def test_stops_must_end_at_the_exit():
    """Purpose: a half-finished route must not be graded as a trip."""
    with pytest.raises(RuntimeError, match="last stop"):
        walk_through(tiny_world(), [Cell(1, 2)])
