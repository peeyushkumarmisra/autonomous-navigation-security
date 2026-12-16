"""
visit.py
What:  One visit to one machine: what the robot measures there, how the trickster fakes it, and
       whether the machine can be trusted. Part A does the checking; this file does the counting.
Core:  tamper, judge, VisitSettings
Shell: Archive
"""

from collections.abc import Callable
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
import pandas as pd

from core import schema, splits
from core.schema import SENSORS, ImageRecord, UnitId
from inspection.attack import telemetry as telemetry_attacks
from inspection.attack import vision as camera_attacks
from inspection.settings import CAMERA_ATTACKS, TELEMETRY_ATTACKS
from inspection.verdict import CLASS_OF_SUBCLASS, Verdict
from inspection.vision.handcrafted import load_images

CLEAN = "clean"
SWAP = "telemetry swap"
TELEMETRY, CAMERA = "telemetry", "camera"
# every attack of Part A, plus the readings of a different kind of machine
ATTACKS = (
    SWAP,
    *(f"{TELEMETRY} {name}" for name in telemetry_attacks.ATTACKS),
    *(f"{CAMERA} {name}" for name in camera_attacks.CAMERA),
)
WRONG_MACHINE = "telemetry: readings look like"


# TYPED
class Visit(NamedTuple):
    """What the robot brings back from one machine. attack says what the trickster did to it."""

    unit: UnitId
    readings: pd.DataFrame
    frames: np.ndarray
    attack: str


# TYPED
@dataclass(frozen=True)
class VisitSettings:
    """How long a visit is and how many odd signs are too many. Meanings are in params.yaml."""

    frames_per_visit: int
    readings_per_visit: int
    odd_frames: int
    odd_readings: int
    attack_share: float
    seed: int

    def __post_init__(self) -> None:
        """
        Purpose:    Catches a limit that no visit could reach.
        Input:      the fields above.
        Output:     None.
        Complexity: O(1) time, O(1) memory.
        Hazards:    ValueError when a rule is broken.
        """
        # CONTRACT
        if not 1 <= self.odd_frames <= self.frames_per_visit:
            raise ValueError("odd_frames must lie between 1 and frames_per_visit")
        if not 1 <= self.odd_readings <= self.readings_per_visit:
            raise ValueError("odd_readings must lie between 1 and readings_per_visit")
        if not 0 <= self.attack_share <= 1:
            raise ValueError("attack_share must lie between 0 and 1")


class Archive:
    """
    Clean data that no model was trained on. It stands in for the robot's own sensors, because the
    machines in Gazebo are only coloured boxes.
    """

    def __init__(
        self, part: str, settings: VisitSettings, records: tuple[ImageRecord, ...]
    ) -> None:
        """
        Purpose:    Reads Part A's data once, so a visit takes milliseconds.
        Input:      part, "val" or "test".
                    settings, VisitSettings.
                    records, all pictures, from startup.read_images.
        Output:     None.
        Complexity: O(images) time, O(rows) memory.
        Hazards:    FileNotFoundError without the dataset folder.
        """
        table = schema.load_telemetry().table.set_index("row_id")
        rows = splits.split_telemetry(table.reset_index())
        images = splits.split_images(records)
        self.settings = settings
        self.scale = telemetry_attacks.sensor_scale(table.loc[list(rows.train)])
        self.readings = table.loc[list(getattr(rows, part))]
        self.machine_type = self.readings["sub_class"].map(CLASS_OF_SUBCLASS)
        self.new_units = frozenset(images.held_out)
        usable = {*getattr(images, part), *images.new_units}
        self.paths: dict[UnitId, list[str]] = {}
        for record in sorted(records, key=lambda record: record.frame):
            if record.path in usable:
                self.paths.setdefault(record.unit, []).append(record.path)

    def take_frames(self, unit: UnitId, rng: np.random.Generator) -> np.ndarray:
        """
        Purpose:    A short clip of one machine.
        Input:      unit, UnitId.
                    rng, numpy Generator.
        Output:     (frames_per_visit, 80, 80, 3) uint8, in time order.
        Complexity: O(frames) time and memory.
        Hazards:    KeyError or ValueError when the unit has too few frames.
        """
        paths, count = self.paths[unit], self.settings.frames_per_visit
        start = int(rng.integers(len(paths) - count + 1))
        return load_images(paths[start : start + count])

    def take_readings(self, machine_type: str, rng: np.random.Generator) -> pd.DataFrame:
        """
        Purpose:    Sensor readings of one kind of machine.
        Input:      machine_type, str, such as "cnc".
                    rng, numpy Generator.
        Output:     DataFrame, readings_per_visit rows.
        Complexity: O(rows) time, O(readings) memory.
        Hazards:    none.
        """
        mine = self.readings[self.machine_type == machine_type]
        picks = rng.choice(len(mine), self.settings.readings_per_visit, replace=False)
        return mine.iloc[picks].copy()

    def visit(self, unit: UnitId, rng: np.random.Generator) -> Visit:
        """
        Purpose:    What an honest machine sends.
        Input:      unit, UnitId.
                    rng, numpy Generator.
        Output:     Visit, clean.
        Complexity: as take_frames and take_readings.
        Hazards:    as take_frames.
        """
        readings = self.take_readings(unit.asset_class.value, rng)
        return Visit(unit, readings, self.take_frames(unit, rng), CLEAN)

    def look_alike(self, unit: UnitId, rng: np.random.Generator) -> np.ndarray:
        """
        Purpose:    Frames of another machine of the same type, for an impersonation.
        Input:      unit, UnitId to imitate.
                    rng, numpy Generator.
        Output:     as take_frames.
        Complexity: as take_frames.
        Hazards:    ValueError when no other machine of this type has enough frames.
        """
        others = [
            other
            for other, paths in self.paths.items()
            if other.asset_class is unit.asset_class
            and other != unit
            and len(paths) >= self.settings.frames_per_visit
        ]
        return self.take_frames(others[rng.integers(len(others))], rng)


def tamper(visit: Visit, attack: str, archive: Archive, rng: np.random.Generator) -> Visit:
    """
    Purpose:    Fakes a whole visit with one attack of Part A, at its greatest strength.
    Input:      visit, Visit, clean.
                attack, one of ATTACKS.
                archive, Archive, for frames and readings of other machines.
                rng, numpy Generator.
    Output:     new Visit that names its attack.
    Complexity: O(frames * pixels) time and memory.
    Hazards:    KeyError on an unknown attack.
    """
    channel, name = attack.split()
    if attack == SWAP:
        others = sorted(set(archive.machine_type) - {visit.unit.asset_class.value})
        readings = archive.take_readings(others[rng.integers(len(others))], rng)
        return visit._replace(readings=readings, attack=attack)
    if channel == TELEMETRY:
        strength = TELEMETRY_ATTACKS.strengths[name][-1]
        target = int(rng.integers(len(SENSORS)))
        block = visit.readings[list(SENSORS)].to_numpy(dtype=float)
        readings = visit.readings.copy()
        readings[list(SENSORS)] = telemetry_attacks.ATTACKS[name](
            block, archive.scale, strength, target, rng
        )
        return visit._replace(readings=readings, attack=attack)
    strength = CAMERA_ATTACKS.strengths[name][-1]
    donors = {"replay": [visit.frames[0]] * len(visit.frames)}
    if name == "impersonation":
        donors[name] = archive.look_alike(visit.unit, rng)
    change: Callable = camera_attacks.CAMERA[name]
    frames = [
        change(frame, strength, rng, donor)
        for frame, donor in zip(visit.frames, donors.get(name, visit.frames), strict=True)
    ]
    return visit._replace(frames=np.stack(frames), attack=attack)


def judge(verdict: Verdict, is_new: bool, settings: VisitSettings) -> tuple[bool, list[str]]:
    """
    Purpose:    Turns single odd signs into one answer. Part A calls a visit suspicious after one
                odd frame, and that accuses every second honest machine.
    Input:      verdict, Verdict of Part A.
                is_new, bool, whether Part A has never seen this machine.
                settings, VisitSettings.
    Output:     (trusted, reasons); reasons is empty when trusted.
    Complexity: O(1) time, O(1) memory.
    Hazards:    A fake that only shows in one or two frames gets through.
    """
    frames = round(verdict.frames_flagged * settings.frames_per_visit)
    readings = round(verdict.readings_flagged * settings.readings_per_visit)
    reasons = [reason for reason in verdict.reasons if reason.startswith(WRONG_MACHINE)]
    if readings >= settings.odd_readings:
        reasons.append(f"telemetry: {readings} of {settings.readings_per_visit} readings look odd")
    if is_new:
        reasons.append("camera: no clean pictures of this machine yet")
    elif frames >= settings.odd_frames:
        reasons.append(f"camera: {frames} of {settings.frames_per_visit} frames look odd")
    return not reasons, reasons
