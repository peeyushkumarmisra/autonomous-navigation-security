"""
params.py
What:  Reads Project B's numbers from params.yaml into a checked, typed object.
Core:  parse_map_params, MapParams
Shell: load_map_params
"""

import math
from dataclasses import dataclass
from pathlib import Path

import yaml

from core.config import PROJECT_ROOT
from core.schema import UnitId
from navigate.maps.generate import MapStyle
from navigate.maps.grid_map import parse_unit

PARAMS_FILE = PROJECT_ROOT / "params.yaml"


# TYPED
@dataclass(frozen=True)
class MapParams:
    """Every number behind the maps. Meanings and units are in params.yaml."""

    styles: tuple[MapStyle, ...]
    sizes: tuple[int, ...]
    seeds: tuple[int, ...]
    open_fraction: float
    roster: tuple[UnitId, ...]
    cell_size_m: float
    resolution_m: float
    wall_pixel: int
    free_pixel: int
    occupied_thresh: float
    free_thresh: float
    preview_dpi: int
    preview_inches: float
    preview_line_pt: float

    def __post_init__(self) -> None:
        """
        Purpose:    Catches a bad number in params.yaml before it reaches a map.
        Input:      the fields above.
        Output:     None.
        Complexity: O(roster) time, O(roster) memory.
        Hazards:    ValueError when a rule is broken.
        """
        # CONTRACT
        if not 0 < self.open_fraction <= 1:
            raise ValueError("open_fraction must be above 0 and at most 1")
        if not 0 < self.resolution_m <= self.cell_size_m:
            raise ValueError("resolution_m must be above 0 and at most cell_size_m")
        if not math.isclose(self.pixels_per_cell * self.resolution_m, self.cell_size_m):
            raise ValueError("cell_size_m must be a whole number of resolution_m steps")
        if not 0 < self.free_thresh < self.occupied_thresh < 1:
            raise ValueError("thresholds need 0 < free_thresh < occupied_thresh < 1")
        if len(set(self.roster)) != len(self.roster):
            raise ValueError("the roster names a unit twice")

    @property
    def pixels_per_cell(self) -> int:
        """
        Purpose:    Image pixels along one side of a grid cell.
        Input:      none.
        Output:     int, pixels.
        Complexity: O(1) time, O(1) memory.
        Hazards:    none; __post_init__ proves the division is exact.
        """
        return round(self.cell_size_m / self.resolution_m)


def parse_map_params(raw: dict) -> MapParams:
    """
    Purpose:    Joins the tunable and fixed map numbers into one object.
    Input:      raw, dict, the whole of params.yaml.
    Output:     MapParams.
    Complexity: O(roster) time, O(roster) memory.
    Hazards:    KeyError when a section is missing. TypeError names a missing or misspelt key.
                ValueError on an unknown style or unit.
    """
    values = {**raw["tunable"]["maps"], **raw["fixed"]["maps"]}
    values["styles"] = tuple(MapStyle(text) for text in values["styles"])
    values["sizes"] = tuple(values["sizes"])
    values["seeds"] = tuple(values["seeds"])
    values["roster"] = tuple(parse_unit(text) for text in values["roster"])
    return MapParams(**values)


def load_map_params(path: Path = PARAMS_FILE) -> MapParams:
    """
    Purpose:    The one place Project B opens params.yaml for its maps.
    Input:      path, Path to the YAML file.
    Output:     MapParams.
    Complexity: O(file) time, O(file) memory.
    Hazards:    FileNotFoundError; everything parse_map_params raises.
    """
    return parse_map_params(yaml.safe_load(path.read_text(encoding="utf-8")))
