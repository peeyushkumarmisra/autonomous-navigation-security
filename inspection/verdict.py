# =====================================================================
# inspection/verdict.py: one answer per asset (the A -> C contract)
# =====================================================================
# BIG PICTURE
#   When the robot reaches an asset in Gazebo (Group C), it needs
#   one answer: can this machine be trusted? This file joins both
#   watchmen into that answer. Group C only displays it; all the
#   judgement lives here, in Group A, where it is tested.
#   inspect(unit, telemetry, frames) -> Verdict is the contract
#   named in the ROADMAP.
#
# WHAT IT DOES
#   - Telemetry: any reading in the bucket, or readings that claim a
#     different machine type than the registry says.
#   - Camera: any frame flagged by the unit check, a type check, DEC
#     or the replay check.
#   - Verdict: TRUSTED, or SUSPICIOUS with every reason listed.
#   - main(): a demo on three real units (clean, spoofed telemetry,
#     impersonated camera) -> RESULTS/a8_verdict_demo.md.
#
# WHAT IT DOES NOT DO
#   No training and no thresholds: it loads what A1 to A8 saved.
#   It does not drive the robot or draw markers (Group C).
#
# PROGRAMMING STYLES
#   Type-driven design: Status and Verdict are frozen types.
#   Negative space: a Verdict is SUSPICIOUS if and only if it has a
#     reason; a silent SUSPICIOUS or a TRUSTED with reasons cannot
#     be built.
# =====================================================================

import json
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

import numpy as np
import pandas as pd

from core import config, schema, splits
from core.schema import AssetClass, SubClass
from inspection.telemetry import train
from inspection.telemetry.ids import TelemetryIDS
from inspection.telemetry.models import ModelKind
from inspection.vision.fit_features import OUT
from inspection.vision.ids import VisionIDS
from inspection.vision.outlier import Alarm
from inspection.vision.sequence import replay_scores

# Which machine type each telemetry sub-class belongs to. Plain
# strings, so it maps table columns and prints cleanly.
CLASS_OF_SUBCLASS: dict[str, str] = {
    sub.value: cls.value for sub, cls in [
        (SubClass.DRONE, AssetClass.DRONE),
        (SubClass.PLC, AssetClass.PLC),
        (SubClass.CNC, AssetClass.CNC),
        (SubClass.ROBOT_ARM_NORMAL, AssetClass.ROBOT_ARM),
        (SubClass.ROBOT_ARM_OVERRIDE, AssetClass.ROBOT_ARM),
        (SubClass.AGV_DOCKED, AssetClass.AGV),
        (SubClass.AGV_MOVING, AssetClass.AGV),
    ]
}


class Status(StrEnum):
    TRUSTED = "trusted"
    SUSPICIOUS = "suspicious"


@dataclass(frozen=True)
class Verdict:
    unit: str
    asset_class: str
    status: Status
    reasons: tuple[str, ...]
    readings_flagged: float
    frames_flagged: float

    def __post_init__(self) -> None:
        if (self.status is Status.SUSPICIOUS) != bool(self.reasons):
            raise AssertionError("SUSPICIOUS needs a reason, and only "
                                 "SUSPICIOUS may have one")


class Inspector:
    """Both watchmen plus the replay line, ready for inspect()."""

    def __init__(self, telemetry: TelemetryIDS, vision: VisionIDS,
                 replay: Alarm, window: int) -> None:
        self.telemetry = telemetry
        self.vision = vision
        self.replay = replay
        self.window = window

    @classmethod
    def load(cls, kind: ModelKind = ModelKind.RF,
             model_dir: Path | None = None,
             vision_dir: Path = OUT) -> "Inspector":
        records = schema.build_image_index()
        image_split = splits.fingerprint(splits.split_images(records))
        saved = json.loads((vision_dir / "replay.json").read_text())
        if saved["split_id"] != image_split:
            raise RuntimeError("replay line is from another split")
        return cls(
            TelemetryIDS.load(kind, model_dir or train.MODEL_DIR),
            VisionIDS.load(vision_dir, image_split),
            Alarm("replay", saved["threshold"]), saved["window"],
        )

    def inspect(self, unit: str, asset_class: str,
                telemetry: pd.DataFrame,
                frames: np.ndarray) -> Verdict:
        """Judge one asset visit. frames must be in time order."""
        reasons = []
        decisions = self.telemetry.screen(telemetry)
        bucket = ~decisions.trusted
        if bucket.any():
            reasons.append(f"telemetry: {bucket.sum()} of "
                           f"{len(bucket)} readings suspicious")
        claimed = {CLASS_OF_SUBCLASS[label]
                   for label in decisions.labels[decisions.trusted]}
        if claimed - {asset_class}:
            reasons.append(f"telemetry: readings look like "
                           f"{sorted(claimed - {asset_class})}, "
                           f"registry says {asset_class}")

        n = len(frames)
        scores = self.vision.score(frames, [unit] * n,
                                   [asset_class] * n)
        flags = self.vision.flags(scores)
        flags["replay"] = self.replay.flags(
            replay_scores(frames, np.zeros(n), self.window))
        for name in flags.columns:
            if flags[name].any():
                reasons.append(f"camera: {name} flagged "
                               f"{int(flags[name].sum())} of {n}")
        return Verdict(
            unit=unit, asset_class=asset_class,
            status=Status.SUSPICIOUS if reasons else Status.TRUSTED,
            reasons=tuple(reasons),
            readings_flagged=float(bucket.mean()),
            frames_flagged=float(flags.any(axis=1).mean()),
        )


# ---------------------------------------------------------------------
# Imperative shell: a demo on three real units
# ---------------------------------------------------------------------
def main(report: Path = config.RESULTS_DIR / "a8_verdict_demo.md"):
    from inspection.vision import handcrafted as hc

    inspector = Inspector.load()
    telemetry = schema.load_telemetry()
    rows = telemetry.table.set_index("row_id").loc[list(
        splits.split_telemetry(telemetry.table).test)]
    records = schema.build_image_index()
    split = splits.split_images(records)
    by_path = {r.path: r for r in records}
    test_units: dict[str, list[str]] = {}
    for p in split.test:
        test_units.setdefault(str(by_path[p].unit), []).append(p)

    lines = ["# Verdict demo (real test data)", ""]
    cases = [("clean", "plc"), ("spoofed telemetry", "cnc"),
             ("impersonated camera", "robot_arm")]
    for case, asset_class in cases:
        # The first known unit of that class with test frames.
        unit = sorted(u for u, ps in test_units.items()
                      if by_path[ps[0]].asset_class == asset_class)[0]
        paths = sorted(test_units[unit],
                       key=lambda p: by_path[p].frame)[:8]
        mine = rows[rows["sub_class"].map(CLASS_OF_SUBCLASS)
                    == asset_class].head(10).copy()
        frames = hc.load_images(paths)
        if case == "spoofed telemetry":
            # Another machine's readings sent under this unit's name.
            mine = rows[rows["sub_class"] == "drone"].head(10)
        if case == "impersonated camera":
            other = [p for p in split.test
                     if by_path[p].asset_class.value == asset_class
                     and str(by_path[p].unit) != unit][:3]
            frames[4:7] = hc.load_images(other)
        verdict = inspector.inspect(unit, asset_class, mine, frames)
        lines += [f"## {case}: {unit}", "",
                  f"- status: **{verdict.status}**",
                  *[f"- {r}" for r in verdict.reasons], ""]
        print(case, unit, verdict.status, verdict.reasons)
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text("\n".join(lines))
    print("saved", report)


if __name__ == "__main__":
    main()
