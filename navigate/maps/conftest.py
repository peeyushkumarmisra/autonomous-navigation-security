"""
conftest.py
What:  A small hand-drawn map that the tests in this folder share. pytest loads it by itself.
Core:  small_parts, small_map
Shell: none
"""

import numpy as np
import pytest

from navigate.maps.grid_map import Asset, Cell, GridMap, parse_unit

SMALL_TEXT = """
#S###
#.A##
#..##
#.A.#
###E#
""".strip()


@pytest.fixture
def small_parts():
    """Purpose: the fields of SMALL_TEXT as a dict, so a test can break one of them."""
    rows = SMALL_TEXT.split("\n")
    assets = (Asset(parse_unit("CNC-M"), Cell(1, 2)), Asset(parse_unit("DRN-D"), Cell(3, 2)))
    free = np.array([[char != "#" for char in row] for row in rows])
    return {"free": free, "entry": Cell(0, 1), "exit": Cell(4, 3), "assets": assets}


@pytest.fixture
def small_map(small_parts):
    """Purpose: a 5x5 map that is easy to check by hand."""
    return GridMap(**small_parts)
