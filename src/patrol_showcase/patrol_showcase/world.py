"""
world.py
What:  Builds the Gazebo world from the same map file that the planners and Nav2 read, so the three
       can't disagree about a wall.
Core:  merge_walls, machine_spot, start_pose, to_sdf
Shell: make_world
"""

import math
from pathlib import Path
from typing import NamedTuple

import numpy as np

from core.schema import AssetClass
from navigate.maps.grid_map import Cell, GridMap, neighbours
from navigate.maps.mapfile import cell_to_xy, load_map
from navigate.params import load_map_params
from patrol_showcase.settings import SimSettings, load_sim_settings

# red, green, blue from 0 to 1, one colour per machine type
COLOURS = {
    AssetClass.DRONE: (0.15, 0.49, 0.88),
    AssetClass.AGV: (0.96, 0.45, 0.19),
    AssetClass.PLC: (0.0, 0.72, 0.58),
    AssetClass.ROBOT_ARM: (0.85, 0.65, 0.0),
    AssetClass.CNC: (0.55, 0.35, 0.85),
}
WALL_COLOUR = (0.45, 0.47, 0.5)

TEMPLATE_FILE = Path(__file__).with_name("world_template.sdf")


# TYPED
class Block(NamedTuple):
    """A rectangle of wall cells: its top-left cell, and how many rows and columns it covers."""

    top: int
    left: int
    rows: int
    cols: int


def merge_walls(free: np.ndarray) -> list[Block]:
    """
    Purpose:    Covers all walls with few large boxes. One box per cell would give the simulator
                over 200 objects to check for collisions on a 20x20 map.
    Input:      free (size, size) bool, True = floor.
    Output:     list of Blocks that cover every wall cell exactly once.
    Complexity: O(size^3) time, O(size^2) memory.
    Hazards:    Greedy, so not always the smallest number of boxes.
    """
    wall, blocks = ~free, []
    for top, left in np.argwhere(wall):
        if not wall[top, left]:
            continue
        stops = np.flatnonzero(~wall[top, left:])
        cols = int(stops[0]) if len(stops) else wall.shape[1] - left
        rows = 1
        while top + rows < len(wall) and wall[top + rows, left : left + cols].all():
            rows += 1
        wall[top : top + rows, left : left + cols] = False
        blocks.append(Block(int(top), int(left), rows, int(cols)))
    return blocks


def machine_spot(grid: GridMap, cell: Cell) -> Cell | None:
    """
    Purpose:    Where a machine stands: on the wall next to the cell the robot stops in, so it
                never blocks the way.
    Input:      grid, GridMap.
                cell, Cell of the machine in the map file.
    Output:     the first wall cell next to it, or None in the middle of a hall.
    Complexity: O(1) time, O(1) memory.
    Hazards:    none.
    """
    for spot in neighbours(cell):
        if min(spot) >= 0 and max(spot) < grid.size and not grid.free[spot]:
            return spot
    return None


def start_pose(grid: GridMap, cell_size_m: float) -> tuple[float, float, float]:
    """
    Purpose:    Where the robot appears in Gazebo, and where Nav2 is told that it is.
    Input:      grid, GridMap.
                cell_size_m, float, metres.
    Output:     (x, y, yaw) floats, metres and radians, at the entry, facing into the map.
    Complexity: O(1) time, O(1) memory.
    Hazards:    Rows grow downwards, y grows upwards. With the sign wrong, the robot faces out.
    """
    entry = grid.entry
    inside = next(
        c for c in neighbours(entry) if 0 <= min(c) <= max(c) < grid.size and grid.free[c]
    )
    x_m, y_m = cell_to_xy(entry, grid.size, cell_size_m)
    return x_m, y_m, math.atan2(entry.row - inside.row, inside.col - entry.col)


def paint(colour: tuple[float, float, float]) -> str:
    """
    Purpose:    The same colour in light and shadow.
    Input:      colour, red, green and blue from 0 to 1.
    Output:     str, an SDF material.
    Complexity: O(1) time, O(1) memory.
    Hazards:    none.
    """
    text = " ".join(map(str, colour))
    return f"<material><ambient>{text} 1</ambient><diffuse>{text} 1</diffuse></material>"


def box(name: str, pose: str, size: str, colour: tuple[float, float, float], solid: bool) -> str:
    """
    Purpose:    One painted box of a link.
    Input:      name, str.
                pose, str, "x y z" of its centre, metres.
                size, str, "x y z", metres.
                colour, red, green and blue from 0 to 1.
                solid, bool, whether the robot can bump into it.
    Output:     str, SDF.
    Complexity: O(1) time, O(1) memory.
    Hazards:    The laser sees every box at its height, solid or not.
    """
    shape = f"<pose>{pose} 0 0 0</pose><geometry><box><size>{size}</size></box></geometry>"
    hull = f'<collision name="{name}_hull">{shape}</collision>' if solid else ""
    return f'                {hull}<visual name="{name}">{shape}{paint(colour)}</visual>'


def to_sdf(
    template: str, grid: GridMap, name: str, cell_size_m: float, settings: SimSettings
) -> str:
    """
    Purpose:    The whole world as text.
    Input:      template, str, the text of world_template.sdf.
                grid, GridMap.
                name, str, name of the world.
                cell_size_m, float, metres.
                settings, SimSettings.
    Output:     str, SDF. The map's lower left corner is at (0, 0), as in the Nav2 map.
    Complexity: O(size^3) time, O(size^2) memory.
    Hazards:    none.
    """
    height = settings.wall_height_m
    walls, machines = [], []
    for number, block in enumerate(merge_walls(grid.free)):
        left, top = cell_to_xy(Cell(block.top, block.left), grid.size, cell_size_m)
        x_m = left + (block.cols - 1) * cell_size_m / 2
        y_m = top - (block.rows - 1) * cell_size_m / 2
        size = f"{block.cols * cell_size_m} {block.rows * cell_size_m} {height}"
        walls.append(box(f"wall_{number}", f"{x_m} {y_m} {height / 2}", size, WALL_COLOUR, True))
    side = cell_size_m * settings.machine_share
    for asset in grid.assets:
        spot = machine_spot(grid, asset.cell)
        if spot is None:
            continue
        x_m, y_m = cell_to_xy(spot, grid.size, cell_size_m)
        z_m = height + settings.machine_height_m / 2
        size = f"{side} {side} {settings.machine_height_m}"
        body = box("body", f"{x_m} {y_m} {z_m}", size, COLOURS[asset.unit.asset_class], False)
        machines.append(
            f'        <model name="{asset.unit}"><static>true</static><link name="link">\n'
            f"{body}\n        </link></model>"
        )
    return template.format(
        name=name,
        step=settings.physics_step_s,
        walls="\n".join(walls),
        machines="\n".join(machines),
    )


def make_world(map_file: Path) -> tuple[Path, tuple[float, float, float]]:
    """
    Purpose:    Writes the world next to its map, ready for Gazebo.
    Input:      map_file, Path of the map's YAML file.
    Output:     (Path of the .sdf file, start pose of the robot).
    Complexity: as to_sdf.
    Hazards:    FileNotFoundError when the maps haven't been built: python3 -m navigate.maps.build
    """
    grid, cell_size_m = load_map(map_file), load_map_params().cell_size_m
    world_file = map_file.with_suffix(".sdf")
    template = TEMPLATE_FILE.read_text(encoding="utf-8")
    text = to_sdf(template, grid, map_file.stem, cell_size_m, load_sim_settings())
    world_file.write_text(text, encoding="utf-8")
    return world_file, start_pose(grid, cell_size_m)
