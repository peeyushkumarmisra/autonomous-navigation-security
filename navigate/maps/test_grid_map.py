"""
test_grid_map.py
What:  Proves that grid_map.py refuses every kind of broken map.
Core:  every test
Shell: none
"""

import numpy as np
import pytest

from navigate.maps.conftest import SMALL_TEXT
from navigate.maps.grid_map import Asset, Cell, GridMap, MapError, parse_unit, to_text


def test_small_map_is_valid(small_map):
    """Purpose: the map that the tests below break is fine to begin with."""
    assert to_text(small_map) == SMALL_TEXT


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"entry": Cell(0, 2)}, "inside a wall"),
        ({"entry": Cell(0, 9)}, "outside"),
        ({"exit": Cell(1, 2)}, "different cells"),
        ({"assets": ()}, "at least one"),
        ({"assets": (Asset(parse_unit("CNC-M"), Cell(2, 3)),)}, "inside a wall"),
        (
            {"assets": tuple(Asset(parse_unit("CNC-M"), Cell(row, 1)) for row in (1, 2))},
            "same unit",
        ),
        ({"free": np.ones((5, 4), dtype=bool)}, "square"),
        ({"free": np.ones((5, 5), dtype=bool)}, "outer wall"),
    ],
)
def test_broken_map_is_refused(change, message, small_parts):
    """Purpose: each rule in GridMap catches its own mistake."""
    with pytest.raises(MapError, match=message):
        GridMap(**{**small_parts, **change})


def test_unreachable_machine_is_refused(small_parts):
    """Purpose: a machine behind a wall would make "visit everything" impossible."""
    small_parts["free"][2, 1:3] = False
    with pytest.raises(MapError, match="can't reach"):
        GridMap(**small_parts)


def test_map_is_read_only(small_map):
    """Purpose: no planner can move a wall by accident."""
    with pytest.raises(ValueError, match="read-only"):
        small_map.free[0, 0] = True


@pytest.mark.parametrize("text", ["XYZ-A", "CNC", "CNC-1"])
def test_unknown_unit_is_refused(text):
    """Purpose: only machines that Project A could know may be on a map."""
    with pytest.raises(ValueError):
        parse_unit(text)
