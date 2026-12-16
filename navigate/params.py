"""
params.py
What:  Reads Project B's numbers from params.yaml into checked, typed objects.
Core:  parse_map_params, parse_params and every class here
Shell: load_map_params, load_params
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


# TYPED
@dataclass(frozen=True)
class WorldParams:
    """The scoring numbers and the time limit. Meanings are in params.yaml."""

    step: float
    bump: float
    asset: float
    exit_full: float
    exit_part: float
    missed: float
    steps_per_cell: float

    def __post_init__(self) -> None:
        """
        Purpose:    Catches scoring that would reward the wrong behaviour.
        Input:      the fields above.
        Output:     None.
        Complexity: O(1) time, O(1) memory.
        Hazards:    ValueError when a rule is broken.
        """
        # CONTRACT
        if self.steps_per_cell <= 0:
            raise ValueError("steps_per_cell must be above 0")
        if self.missed < 0 or self.exit_full < self.exit_part:
            raise ValueError("skipping machines must never pay more than visiting them all")


# TYPED
@dataclass(frozen=True)
class TabularParams:
    """The settings of the two table learners. Meanings are in params.yaml."""

    episodes: int
    learning_rate: float
    discount: float
    explore_start: float
    explore_end: float
    explore_decay: float

    def __post_init__(self) -> None:
        """
        Purpose:    Catches settings that can't learn.
        Input:      the fields above.
        Output:     None.
        Complexity: O(1) time, O(1) memory.
        Hazards:    ValueError when a rule is broken.
        """
        # CONTRACT
        if self.episodes < 1 or not 0 < self.learning_rate <= 1 or not 0 <= self.discount < 1:
            raise ValueError("need episodes >= 1, 0 < learning_rate <= 1, 0 <= discount < 1")
        if not 0 <= self.explore_end <= self.explore_start <= 1 or not 0 < self.explore_decay <= 1:
            raise ValueError("need 0 <= explore_end <= explore_start <= 1 and a decay up to 1")


# TYPED
@dataclass(frozen=True)
class DeepParams:
    """The settings of the two neural learners. Meanings are in params.yaml."""

    moves_per_cell: int
    players: int
    hidden: tuple[int, ...]
    learning_rate: float
    discount: float
    explore_start: float
    explore_end: float
    explore_share: float
    memory: int
    warm_up: int
    batch: int
    copy_every: int
    reward_scale: float
    max_grad: float
    device: str

    def __post_init__(self) -> None:
        """
        Purpose:    Catches settings that can't learn, before an hour of training.
        Input:      the fields above.
        Output:     None.
        Complexity: O(1) time, O(1) memory.
        Hazards:    ValueError when a rule is broken.
        """
        # CONTRACT
        if min(self.moves_per_cell, self.players, self.batch, self.copy_every) < 1:
            raise ValueError("moves_per_cell, players, batch and copy_every must be at least 1")
        if not self.batch <= self.warm_up <= self.memory or self.memory % self.players:
            raise ValueError("need batch <= warm_up <= memory, and memory in whole rounds")
        if not 0 <= self.discount < 1 or not 0 < self.explore_share <= 1:
            raise ValueError("need 0 <= discount < 1 and 0 < explore_share <= 1")
        if not 0 <= self.explore_end <= self.explore_start <= 1:
            raise ValueError("need 0 <= explore_end <= explore_start <= 1")


# TYPED
@dataclass(frozen=True)
class CompareParams:
    """What the comparison runs and how it judges. Meanings are in params.yaml."""

    table_repeats: int
    deep_map_seeds: tuple[int, ...]
    unseen_seeds: tuple[int, ...]
    settle_window: int
    settle_band: float
    breaks_below: float
    workers: int


# TYPED
@dataclass(frozen=True)
class ChartParams:
    """Sizes of the pictures in PLOTS/. Meanings are in params.yaml."""

    dpi: int
    panel_inches: float
    row_inches: float
    line_pt: float
    size_shown: int


# TYPED
@dataclass(frozen=True)
class Params:
    """Everything Project B reads from params.yaml. knobs maps a name to the numbers it changes."""

    maps: MapParams
    world: WorldParams
    tabular: TabularParams
    deep: DeepParams
    compare: CompareParams
    charts: ChartParams
    knobs: dict[str, dict[str, dict[str, float]]]

    def __post_init__(self) -> None:
        """
        Purpose:    Keeps practice and test maps apart, and fails now instead of after an hour.
        Input:      the fields above.
        Output:     None.
        Complexity: O(seeds) time, O(seeds) memory.
        Hazards:    ValueError when a rule is broken.
        """
        practised = set(self.maps.seeds)
        # NEGATIVE SPACE
        if practised & set(self.compare.unseen_seeds):
            raise ValueError("a map can't be both practised on and unseen")
        # CONTRACT
        if not set(self.compare.deep_map_seeds) <= practised:
            raise ValueError("deep_map_seeds must come from the maps' own seeds")
        if (
            MapStyle.CORRIDORS not in self.maps.styles
            or self.charts.size_shown not in self.maps.sizes
        ):
            raise ValueError("the route picture needs corridors, in a size that is built")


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


def parse_params(raw: dict) -> Params:
    """
    Purpose:    Turns the whole file into one object, so a run uses one set of numbers.
    Input:      raw, dict, the whole of params.yaml.
    Output:     Params.
    Complexity: O(file) time, O(file) memory.
    Hazards:    as parse_map_params.
    """
    tunable = raw["tunable"]
    deep = {**tunable["deep"], "hidden": tuple(tunable["deep"]["hidden"])}
    compare = dict(tunable["compare"])
    compare["deep_map_seeds"] = tuple(compare["deep_map_seeds"])
    compare["unseen_seeds"] = tuple(compare["unseen_seeds"])
    return Params(
        maps=parse_map_params(raw),
        world=WorldParams(**tunable["world"]),
        tabular=TabularParams(**tunable["tabular"]),
        deep=DeepParams(**deep),
        compare=CompareParams(**compare),
        charts=ChartParams(**raw["fixed"]["charts"]),
        knobs=tunable["knobs"],
    )


def load_map_params(path: Path = PARAMS_FILE) -> MapParams:
    """
    Purpose:    Opens params.yaml for step B1, which only needs the map numbers.
    Input:      path, Path to the YAML file.
    Output:     MapParams.
    Complexity: O(file) time, O(file) memory.
    Hazards:    FileNotFoundError; everything parse_map_params raises.
    """
    return parse_map_params(yaml.safe_load(path.read_text(encoding="utf-8")))


def load_params(path: Path = PARAMS_FILE) -> Params:
    """
    Purpose:    Opens params.yaml for every later step of Project B.
    Input:      path, Path to the YAML file.
    Output:     Params.
    Complexity: O(file) time, O(file) memory.
    Hazards:    FileNotFoundError; everything parse_params raises.
    """
    return parse_params(yaml.safe_load(path.read_text(encoding="utf-8")))
