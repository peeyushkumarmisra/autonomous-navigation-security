"""
test_views.py
What:  Proves that the network sees the right map, checked picture by picture.
Core:  every test
Shell: none
"""

import numpy as np
import pytest

from navigate.fakes import tiny_world
from navigate.maps.grid_map import Cell
from navigate.planners.views import MapViews
from navigate.world import State


def picture(*cells):
    """Purpose: a 4x4 picture that is 1 in these cells."""
    result = np.zeros((4, 4))
    for cell in cells:
        result[cell] = 1
    return result


def test_pictures_show_walls_machines_exit_and_robot():
    """Purpose: the network can't learn what it can't see."""
    world = tiny_world()
    views = MapViews(world, "cpu")
    states = [State(Cell(0, 1), 0, 0), State(Cell(1, 2), 1, 2), State(Cell(3, 2), 3, 6)]
    seen = views.look(views.places(states)).numpy().reshape(3, 4, 4, 4)
    machines = [picture((1, 2), (2, 1)), picture((2, 1)), picture()]
    for state, pictures, left in zip(states, seen, machines, strict=True):
        expected = [~world.grid.free, left, picture((3, 2)), picture(state.cell)]
        np.testing.assert_array_equal(pictures, expected)


def test_looking_changes_nothing():
    """Purpose: the pictures are shared, so a visited machine must come back next time."""
    views = MapViews(tiny_world(), "cpu")
    fresh, done = views.places([State(Cell(1, 1), 0, 0)]), views.places([State(Cell(1, 1), 3, 0)])
    before = views.look(fresh).clone()
    views.look(done)
    assert views.look(fresh).equal(before)


def test_robot_inside_a_wall_is_refused():
    """Purpose: an impossible state must not become a blank picture."""
    with pytest.raises(KeyError):
        MapViews(tiny_world(), "cpu").places([State(Cell(0, 0), 0, 0)])
