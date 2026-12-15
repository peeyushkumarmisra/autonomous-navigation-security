"""
mapfile.py
What:  Saves a map in Nav2's format (.pgm image + .yaml) and reads it back. One file pair serves
       the planners, Nav2 and the Gazebo world, so they can't drift apart.
Core:  cell_to_xy, to_pixels, from_pixels, to_metadata, from_metadata
Shell: save_map, load_map
"""

import math
from pathlib import Path

import cv2
import numpy as np
import yaml

from navigate.maps.grid_map import Asset, Cell, GridMap, MapError, parse_unit
from navigate.params import MapParams

PIXEL_MAX = np.iinfo(np.uint8).max


def cell_to_xy(cell: Cell, size: int, cell_size_m: float) -> tuple[float, float]:
    """
    Purpose:    Turns a grid cell into the goal position Nav2 drives to.
    Input:      cell, Cell.
                size, int, cells per side.
                cell_size_m, float, metres.
    Output:     (x, y) floats, metres, the cell's centre in the map frame.
    Complexity: O(1) time, O(1) memory.
    Hazards:    y is flipped: row 0 is the top of the image but the largest y. Mixing the two up
                gives a mirrored map that still looks valid.
    """
    half = cell_size_m / 2
    return cell.col * cell_size_m + half, (size - 1 - cell.row) * cell_size_m + half


def to_pixels(free: np.ndarray, params: MapParams) -> np.ndarray:
    """
    Purpose:    Draws the grid at Nav2's resolution. Nav2 plans at the image's resolution, so one
                pixel per cell would be far too coarse to drive on.
    Input:      free (size, size) bool, True = floor.
                params, MapParams.
    Output:     (size * k, size * k) uint8, k = pixels per cell.
    Complexity: O((size * k)^2) time and memory.
    Hazards:    none.
    """
    cells = np.where(free, params.free_pixel, params.wall_pixel).astype(np.uint8)
    return cells.repeat(params.pixels_per_cell, axis=0).repeat(params.pixels_per_cell, axis=1)


def from_pixels(pixels: np.ndarray, meta: dict) -> np.ndarray:
    """
    Purpose:    Reads the grid back with the same wall and floor rule that Nav2 uses.
    Input:      pixels (h, w) uint8.
                meta, dict, the map's YAML content.
    Output:     (size, size) bool, True = floor.
    Complexity: O(h * w) time and memory.
    Hazards:    MapError when a pixel is neither wall nor floor, or a cell holds both. That
                happens when someone edits the image by hand.
    """
    per_cell = round(meta["patrol"]["cell_size_m"] / meta["resolution"])
    height, width = pixels.shape
    # CONTRACT
    if height % per_cell or width % per_cell:
        raise MapError(f"a {width}x{height} image doesn't divide into {per_cell}-pixel cells")
    darkness = 1 - pixels / PIXEL_MAX
    wall = darkness >= meta["occupied_thresh"]
    floor = darkness <= meta["free_thresh"]
    free = floor[::per_cell, ::per_cell]
    # NEGATIVE SPACE
    if not (wall | floor).all():
        raise MapError("the image has pixels that are neither wall nor floor")
    if (free.repeat(per_cell, axis=0).repeat(per_cell, axis=1) != floor).any():
        raise MapError("a grid cell is part wall, part floor")
    return free


def to_metadata(grid: GridMap, image_name: str, params: MapParams) -> dict:
    """
    Purpose:    The YAML half of the map: Nav2's own keys, plus a "patrol" block with the machines.
                Nav2 ignores keys it doesn't know.
    Input:      grid, GridMap.
                image_name, str, the .pgm next to the YAML.
                params, MapParams.
    Output:     dict of plain Python values, ready for YAML.
    Complexity: O(assets) time, O(assets) memory.
    Hazards:    none.
    """
    assets = {}
    for asset in grid.assets:
        x_m, y_m = cell_to_xy(asset.cell, grid.size, params.cell_size_m)
        assets[str(asset.unit)] = {"cell": list(asset.cell), "x_m": x_m, "y_m": y_m}
    return {
        "image": image_name,
        "mode": "trinary",
        "resolution": params.resolution_m,
        "origin": [0.0, 0.0, 0.0],
        "negate": 0,
        "occupied_thresh": params.occupied_thresh,
        "free_thresh": params.free_thresh,
        "patrol": {
            "cell_size_m": params.cell_size_m,
            "entry": list(grid.entry),
            "exit": list(grid.exit),
            "assets": assets,
        },
    }


def from_metadata(free: np.ndarray, meta: dict) -> GridMap:
    """
    Purpose:    Joins the image and the YAML back into one checked map.
    Input:      free (size, size) bool, True = floor.
                meta, dict, the map's YAML content.
    Output:     GridMap.
    Complexity: O(size^2) time, O(size^2) memory.
    Hazards:    MapError when a machine's metres and cell disagree, or any GridMap rule breaks.
    """
    patrol = meta["patrol"]
    assets = []
    for name, spot in patrol["assets"].items():
        cell = Cell(*spot["cell"])
        x_m, y_m = cell_to_xy(cell, len(free), patrol["cell_size_m"])
        # NEGATIVE SPACE
        if not (math.isclose(x_m, spot["x_m"]) and math.isclose(y_m, spot["y_m"])):
            raise MapError(f"{name}: cell {list(cell)} and its metres point to different places")
        assets.append(Asset(parse_unit(name), cell))
    return GridMap(free, Cell(*patrol["entry"]), Cell(*patrol["exit"]), tuple(assets))


def save_map(grid: GridMap, folder: Path, name: str, params: MapParams) -> Path:
    """
    Purpose:    Writes <name>.pgm and <name>.yaml.
    Input:      grid, GridMap.
                folder, Path, created if missing.
                name, str, file name without an ending.
                params, MapParams.
    Output:     Path of the YAML file, the one Nav2's map server is given.
    Complexity: O((size * k)^2) time and memory, k = pixels per cell.
    Hazards:    Overwrites a map with the same name. OSError when the disk refuses.
    """
    folder.mkdir(parents=True, exist_ok=True)
    image_path = folder / f"{name}.pgm"
    yaml_path = folder / f"{name}.yaml"
    _, encoded = cv2.imencode(image_path.suffix, to_pixels(grid.free, params))
    image_path.write_bytes(encoded.tobytes())
    meta = to_metadata(grid, image_path.name, params)
    yaml_path.write_text(yaml.safe_dump(meta, sort_keys=False), encoding="utf-8")
    return yaml_path


def load_map(yaml_path: Path) -> GridMap:
    """
    Purpose:    The only way a planner gets a map from disk.
    Input:      yaml_path, Path.
    Output:     GridMap.
    Complexity: O((size * k)^2) time and memory, k = pixels per cell.
    Hazards:    FileNotFoundError; MapError on a damaged image or a broken map.
    """
    meta = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    image_path = yaml_path.parent / meta["image"]
    data = np.frombuffer(image_path.read_bytes(), dtype=np.uint8)
    pixels = cv2.imdecode(data, cv2.IMREAD_GRAYSCALE)
    # CONTRACT
    if pixels is None:
        raise MapError(f"{image_path} isn't a readable image")
    return from_metadata(from_pixels(pixels, meta), meta)
