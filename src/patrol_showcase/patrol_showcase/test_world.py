"""
test_world.py
What:  Proves that the Gazebo world has the same walls and machines as the map file. No ROS needed.
Core:  every test
Shell: none; load_params reads the real params.yaml once
"""

import math
import xml.etree.ElementTree as ET
from itertools import product

import numpy as np
import pytest

from navigate.fakes import tiny_world
from navigate.maps.generate import MapStyle, generate_map
from navigate.maps.grid_map import Cell
from navigate.maps.mapfile import cell_to_xy, save_map
from navigate.params import load_params
from patrol_showcase.settings import SimSettings, load_sim_settings, read_section
from patrol_showcase.world import (
    TEMPLATE_FILE,
    machine_spot,
    make_world,
    merge_walls,
    start_pose,
    to_sdf,
)

MAPS = load_params().maps
ALL_MAPS = list(product(MAPS.styles, MAPS.sizes, MAPS.seeds))
SETTINGS = load_sim_settings()


def boxes(sdf, model):
    """Purpose: (x, y, width, depth) of every visible box of one model."""
    found = []
    for visual in ET.fromstring(sdf).findall(f".//model[@name='{model}']//visual"):
        x_m, y_m = map(float, visual.find("pose").text.split()[:2])
        width, depth = map(float, visual.find("geometry/box/size").text.split()[:2])
        found.append((x_m, y_m, width, depth))
    return found


@pytest.mark.parametrize(("style", "size", "seed"), ALL_MAPS)
def test_world_has_the_walls_of_the_map(style, size, seed):
    """Purpose: a wall that only one of the two knows makes the robot crash or get lost."""
    grid = generate_map(style, size, seed, MAPS.open_fraction, MAPS.roster)
    sdf = to_sdf(TEMPLATE_FILE.read_text("utf-8"), grid, "test", MAPS.cell_size_m, SETTINGS)
    walls = np.zeros_like(grid.free, dtype=int)
    for x_m, y_m, width, depth in boxes(sdf, "walls"):
        for row, col in product(range(size), repeat=2):
            cell_x, cell_y = cell_to_xy(Cell(row, col), size, MAPS.cell_size_m)
            walls[row, col] += abs(cell_x - x_m) < width / 2 and abs(cell_y - y_m) < depth / 2
    np.testing.assert_array_equal(walls, ~grid.free)
    assert len(merge_walls(grid.free)) < (~grid.free).sum() / 2


def test_machines_stand_beside_the_way_not_on_it():
    """Purpose: the laser must not see a machine where the map shows floor."""
    grid = generate_map(MapStyle.CORRIDORS, 10, 0, MAPS.open_fraction, MAPS.roster)
    sdf = to_sdf(TEMPLATE_FILE.read_text("utf-8"), grid, "test", MAPS.cell_size_m, SETTINGS)
    for asset in grid.assets:
        ((x_m, y_m, _, _),) = boxes(sdf, str(asset.unit))
        spot = machine_spot(grid, asset.cell)
        assert not grid.free[spot]
        assert (x_m, y_m) == pytest.approx(cell_to_xy(spot, grid.size, MAPS.cell_size_m))
        assert math.dist(spot, asset.cell) == 1


def test_robot_starts_at_the_entry_and_looks_inside():
    """Purpose: with the wrong sign, the first drive would lead out of the map."""
    x_m, y_m, yaw = start_pose(tiny_world().grid, 1.0)
    assert (x_m, y_m) == (1.5, 3.5)
    assert yaw == pytest.approx(-math.pi / 2)


def test_world_is_saved_next_to_its_map(tmp_path):
    """Purpose: one name for the map, the world and Nav2."""
    grid = generate_map(MapStyle.ROOMS, 10, 1, MAPS.open_fraction, MAPS.roster)
    world_file, _ = make_world(save_map(grid, tmp_path, "rooms_10_s1", MAPS))
    assert world_file == tmp_path / "rooms_10_s1.sdf"
    assert ET.parse(world_file).find("world").get("name") == "rooms_10_s1"


def test_settings_are_checked():
    """Purpose: a typo in params.yaml shows up before Gazebo opens."""
    with pytest.raises(ValueError):
        SimSettings("map", 0.0, 0.4, 0.5, 0.7, 0.01)
    with pytest.raises(ValueError):
        SimSettings("map", 0.003, 0.4, 0.5, 1.5, 0.01)
    with pytest.raises(KeyError, match="simulater"):
        read_section("simulater")
