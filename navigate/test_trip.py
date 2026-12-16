"""
test_trip.py
What:  Proves that a trip is counted correctly and always ends.
Core:  every test
Shell: none
"""

from navigate.fakes import tiny_world
from navigate.maps.grid_map import Cell
from navigate.trip import take_trip
from navigate.world import Action, Ending

UP, DOWN, LEFT, RIGHT = Action


def test_trip_counts_what_the_robot_did():
    """Purpose: every result in Project B is read off a Trip."""
    plan = iter([LEFT, DOWN, RIGHT, DOWN, DOWN])
    trip = take_trip(tiny_world(), lambda state: next(plan))
    assert trip.cells[:3] == (Cell(0, 1), Cell(0, 1), Cell(1, 1))
    assert (trip.moves, trip.bumps, trip.machines) == (5, 1, 1)
    assert trip.reward == -5 - 1 + 50 - 1 + (-1 + 100 - 10)
    assert trip.ending is Ending.EXIT


def test_stuck_planner_runs_out_of_time():
    """Purpose: a planner that walks into a wall forever must not hang the comparison."""
    world = tiny_world()
    trip = take_trip(world, lambda state: UP)
    assert trip.ending is Ending.TIME_UP
    assert trip.moves == trip.bumps == world.max_steps
