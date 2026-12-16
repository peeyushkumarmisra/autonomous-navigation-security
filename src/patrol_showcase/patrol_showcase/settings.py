"""
settings.py
What:  Reads the numbers for the simulator from the project's params.yaml into a checked object.
Core:  SimSettings
Shell: read_section, load_sim_settings
"""

from dataclasses import dataclass

import yaml

from navigate.params import PARAMS_FILE


# TYPED
@dataclass(frozen=True)
class SimSettings:
    """What the Gazebo world looks like. Meanings and units are in params.yaml."""

    map_name: str
    physics_step_s: float
    wall_height_m: float
    machine_height_m: float
    machine_share: float
    spawn_height_m: float

    def __post_init__(self) -> None:
        """
        Purpose:    Catches a world the robot can't see or that can't run.
        Input:      the fields above.
        Output:     None.
        Complexity: O(1) time, O(1) memory.
        Hazards:    ValueError when a rule is broken.
        """
        # CONTRACT
        if min(self.physics_step_s, self.wall_height_m, self.machine_height_m) <= 0:
            raise ValueError("physics_step_s, wall_height_m and machine_height_m must be above 0")
        if not 0 < self.machine_share <= 1:
            raise ValueError("machine_share must be above 0 and at most 1")


def read_section(name: str) -> dict:
    """
    Purpose:    The numbers of one node. Launch files hand them over as ROS parameters, so
                params.yaml stays the only place with numbers.
    Input:      name, str, a section that stands under tunable, fixed or both.
    Output:     dict, both parts joined.
    Complexity: O(file) time, O(file) memory.
    Hazards:    KeyError when neither part has the section.
    """
    raw = yaml.safe_load(PARAMS_FILE.read_text(encoding="utf-8"))
    parts = [raw[kind][name] for kind in ("tunable", "fixed") if name in raw[kind]]
    # CONTRACT
    if not parts:
        raise KeyError(f"params.yaml has no section named {name!r}")
    return {key: value for part in parts for key, value in part.items()}


def load_sim_settings() -> SimSettings:
    """
    Purpose:    Settings for the world generator and the launch files.
    Input:      none; reads params.yaml.
    Output:     SimSettings.
    Complexity: O(file) time, O(file) memory.
    Hazards:    TypeError names a missing or misspelt key.
    """
    return SimSettings(**read_section("simulator"))
