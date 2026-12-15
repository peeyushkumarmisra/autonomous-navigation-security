"""
test_generate.py
What:  Proves that generate.py's maps are repeatable, connected and as open as the legacy maze.
Core:  make and every test
Shell: none
"""

from itertools import product

import numpy as np
import pytest

from navigate.maps.generate import MapStyle, carve_spine, generate_map, grow_floor
from navigate.maps.grid_map import MapError, neighbours, reachable, to_text
from navigate.params import load_map_params

PARAMS = load_map_params()
ALL_MAPS = list(product(PARAMS.styles, PARAMS.sizes, PARAMS.seeds))
ROOMS, CORRIDORS = MapStyle.ROOMS, MapStyle.CORRIDORS
LEGACY_SIZE, LEGACY_FLOOR = 10, 38

KNOWN_ROOMS = """
#S########
#....#####
#A.A..####
#.A...A.##
#..A.A.A.#
###A....A#
###.#.A..#
########.#
#######..#
########E#
""".strip()

KNOWN_CORRIDORS = """
#S########
#.....#.##
#.#A##A..#
#.#....#.#
#.A.##AA.#
#.#....#.#
#.A###A#A#
#####.A..#
########A#
########E#
""".strip()


def make(style, size, seed):
    """Purpose: a generated map with the project's own settings."""
    return generate_map(style, size, seed, PARAMS.open_fraction, PARAMS.roster)


@pytest.mark.parametrize(("style", "size", "seed"), ALL_MAPS)
def test_same_seed_gives_the_same_map(style, size, seed):
    """Purpose: every planner comparison depends on this."""
    one, two = make(style, size, seed), make(style, size, seed)
    assert to_text(one) == to_text(two)
    assert one.assets == two.assets


def test_every_map_is_different():
    """Purpose: "unseen maps" in B6 must really be unseen."""
    assert len({to_text(make(*key)) for key in ALL_MAPS}) == len(ALL_MAPS)


def test_known_maps_never_change():
    """Purpose: saved results belong to a map, so a silent change of the generator must fail."""
    assert to_text(make(ROOMS, LEGACY_SIZE, 0)) == KNOWN_ROOMS
    assert to_text(make(CORRIDORS, LEGACY_SIZE, 0)) == KNOWN_CORRIDORS


@pytest.mark.parametrize(("size", "seed"), list(product(PARAMS.sizes, PARAMS.seeds)))
def test_corridors_have_no_rooms(size, seed):
    """Purpose: a 2x2 block of floor is a room, and rooms make walls irrelevant to a planner."""
    free = make(CORRIDORS, size, seed).free
    assert not (free[1:, 1:] & free[1:, :-1] & free[:-1, 1:] & free[:-1, :-1]).any()


def test_legacy_size_keeps_the_legacy_floor_count():
    """Purpose: B4 repeats the legacy 10x10 result, so the maze must be equally open."""
    entry_and_exit = 2
    assert make(ROOMS, LEGACY_SIZE, 0).free.sum() == LEGACY_FLOOR + entry_and_exit


@pytest.mark.parametrize(("style", "size", "seed"), ALL_MAPS)
def test_all_floor_is_connected(style, size, seed):
    """Purpose: the robot can reach every machine, and no floor is walled off."""
    grid = make(style, size, seed)
    assert len(reachable(grid.free, grid.entry)) == grid.free.sum()


def test_spine_only_steps_to_a_neighbour():
    """Purpose: a spine with a gap would cut the maze in two."""
    spine = carve_spine(max(PARAMS.sizes), np.random.default_rng(0))
    assert all(b in neighbours(a) for a, b in zip(spine, spine[1:], strict=False))


@pytest.mark.parametrize(("style", "target"), [(ROOMS, 0), (ROOMS, 65), (CORRIDORS, 64)])
def test_impossible_floor_count_is_refused(style, target):
    """Purpose: 64 inner cells exist, and corridors fill up sooner. Neither may hang the loop."""
    rng = np.random.default_rng(0)
    with pytest.raises(MapError, match="floor cells"):
        grow_floor(carve_spine(LEGACY_SIZE, rng), LEGACY_SIZE, target, style, rng)


def test_too_many_machines_are_refused():
    """Purpose: two machines must never share a cell."""
    with pytest.raises(MapError, match="don't fit"):
        generate_map(ROOMS, 5, 0, PARAMS.open_fraction, PARAMS.roster)
