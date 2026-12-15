"""
test_mapfile.py
What:  Proves that a map survives a trip to disk, and that mapfile.py refuses a damaged one.
Core:  test_metres_follow_the_ros_convention
Shell: every other test; they write to pytest's tmp_path
"""

from itertools import product

import cv2
import pytest
import yaml

from navigate.maps.generate import generate_map
from navigate.maps.grid_map import Cell, MapError, to_text
from navigate.maps.mapfile import cell_to_xy, load_map, save_map
from navigate.params import load_map_params

PARAMS = load_map_params()
ALL_MAPS = list(product(PARAMS.styles, PARAMS.sizes, PARAMS.seeds))


@pytest.mark.parametrize(("style", "size", "seed"), ALL_MAPS)
def test_map_survives_saving_and_loading(style, size, seed, tmp_path):
    """Purpose: planners, Nav2 and Gazebo all get exactly the map that was generated."""
    grid = generate_map(style, size, seed, PARAMS.open_fraction, PARAMS.roster)
    loaded = load_map(save_map(grid, tmp_path, "m", PARAMS))
    assert to_text(loaded) == to_text(grid)
    assert loaded.assets == grid.assets


def test_metres_follow_the_ros_convention(small_map):
    """Purpose: y points up in ROS and down in an image; a mix-up would mirror the world."""
    bottom_left = cell_to_xy(Cell(small_map.size - 1, 0), small_map.size, 1.0)
    top_left = cell_to_xy(Cell(0, 0), small_map.size, 1.0)
    assert bottom_left == (0.5, 0.5)
    assert top_left == (0.5, 4.5)


def test_machine_metres_land_on_floor_the_way_nav2_reads_it(tmp_path):
    """Purpose: repeats Nav2's own steps (threshold, flip, divide) without using our loader."""
    grid = generate_map(*ALL_MAPS[-1], PARAMS.open_fraction, PARAMS.roster)
    meta = yaml.safe_load(save_map(grid, tmp_path, "m", PARAMS).read_text())
    pixels = cv2.imread(str(tmp_path / meta["image"]), cv2.IMREAD_GRAYSCALE)
    nav2_free = (1 - pixels / 255 <= meta["free_thresh"])[::-1]
    for spot in meta["patrol"]["assets"].values():
        row, col = (int(spot[axis] / meta["resolution"]) for axis in ("y_m", "x_m"))
        assert nav2_free[row, col]


@pytest.mark.parametrize(
    ("value", "area", "message"),
    [(128, (slice(0, 20), slice(0, 20)), "neither"), (254, (0, 0), "part wall")],
)
def test_hand_edited_image_is_refused(value, area, message, small_map, tmp_path):
    """Purpose: a stray brush stroke must not turn into a wall or a gap."""
    path = save_map(small_map, tmp_path, "m", PARAMS)
    image = str(tmp_path / "m.pgm")
    pixels = cv2.imread(image, cv2.IMREAD_GRAYSCALE)
    pixels[area] = value
    cv2.imwrite(image, pixels)
    with pytest.raises(MapError, match=message):
        load_map(path)


def test_damaged_image_is_refused(small_map, tmp_path):
    """Purpose: a half-written file gives a clear error."""
    path = save_map(small_map, tmp_path, "m", PARAMS)
    (tmp_path / "m.pgm").write_bytes(b"not an image")
    with pytest.raises(MapError, match="readable"):
        load_map(path)


def test_moved_machine_is_refused(small_map, tmp_path):
    """Purpose: the cell and the metres are two copies of one fact, so they must agree."""
    path = save_map(small_map, tmp_path, "m", PARAMS)
    meta = yaml.safe_load(path.read_text())
    meta["patrol"]["assets"]["CNC-M"]["x_m"] += 1
    path.write_text(yaml.safe_dump(meta, sort_keys=False))
    with pytest.raises(MapError, match="different places"):
        load_map(path)
