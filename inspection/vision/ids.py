# =====================================================================
# inspection/vision/ids.py: the Image Watchman, assembled (A6)
# =====================================================================
# BIG PICTURE
#   The camera-channel twin of inspection/telemetry/ids.py. It holds
#   everything fitted in A5 and A6 (feature spaces, unit check, two
#   type checks, DEC, and their alarm lines) as one object, so A8
#   and the Verdict can say "score these frames" in one call.
#
# WHAT IT DOES
#   - fit(): fits every normal model on TRAIN images.
#   - set_alarms(): one alarm line per detector from CLEAN
#     validation scores (1% budget).
#   - score(): images + the unit and class the registry claims ->
#     one score per detector per image.
#   - flags(): which scores cross their line.
#   - save() / load(), tied to the split they were fitted on.
#
# WHAT IT DOES NOT DO
#   - No replay check: that needs a sequence of frames and lives in
#     sequence.py (A7).
#   - It never sees an attacked image while fitting.
#
# PROGRAMMING STYLES
#   Design by contract: flags() before set_alarms() raises; load()
#     refuses another split.
#   Type-driven design: Detector names the four image detectors.
# =====================================================================

from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from inspection.settings import DEC, DETECTORS, DecConfig
from inspection.vision import dec as dec_module
from inspection.vision import handcrafted as hc
from inspection.vision.clusters import TypeCheck, UnitCheck
from inspection.vision.features import FittedFeatures, Kind
from inspection.vision.outlier import Alarm, fit_threshold


class Detector(StrEnum):
    UNIT = "unit_colour"
    TYPE_HOG = "type_hog"
    TYPE_ENCODER = "type_encoder"
    DEC = "dec"


@dataclass
class VisionIDS:
    features: FittedFeatures
    unit_check: UnitCheck
    type_checks: dict[Kind, TypeCheck]
    dec: dec_module.DecModel
    alarms: dict[Detector, Alarm] = field(default_factory=dict)

    @classmethod
    def fit(cls, features: FittedFeatures, images: np.ndarray,
            units, classes, seed: int,
            dec_cfg: DecConfig = DEC) -> "VisionIDS":
        points = features.transform(images)
        unit_check = UnitCheck(DETECTORS).fit(points[Kind.COLOUR],
                                              units)
        type_checks = {
            kind: TypeCheck(DETECTORS, seed).fit(points[kind],
                                                 classes, units)
            for kind in (Kind.HOG, Kind.ENCODER)
        }
        crops = hc.grey_crops(images, features.encoder.cfg.crop_size)
        dec = dec_module.fit_dec(features.encoder, crops, dec_cfg,
                                 seed)
        return cls(features, unit_check, type_checks, dec)

    def score(self, images: np.ndarray, units,
              classes) -> pd.DataFrame:
        """Higher = stranger. NaN = no baseline (unit check only)."""
        points = self.features.transform(images)
        crops = hc.grey_crops(images,
                              self.features.encoder.cfg.crop_size)
        return pd.DataFrame({
            Detector.UNIT.value: self.unit_check.score(
                points[Kind.COLOUR], units),
            Detector.TYPE_HOG.value: self.type_checks[Kind.HOG].score(
                points[Kind.HOG], classes),
            Detector.TYPE_ENCODER.value:
                self.type_checks[Kind.ENCODER].score(
                    points[Kind.ENCODER], classes),
            Detector.DEC.value: dec_module.score(self.dec, crops),
        })

    def set_alarms(self, clean_val: pd.DataFrame,
                   false_alarm: float = DETECTORS.false_alarm) -> None:
        self.alarms = {
            d: Alarm(d.value, fit_threshold(clean_val[d.value],
                                            false_alarm))
            for d in Detector
        }

    def flags(self, scores: pd.DataFrame) -> pd.DataFrame:
        if not self.alarms:
            raise RuntimeError("set_alarms() first, on clean val data")
        return pd.DataFrame({
            d.value: self.alarms[d].flags(scores[d.value].to_numpy())
            for d in Detector
        })

    def save(self, folder: Path) -> Path:
        folder.mkdir(parents=True, exist_ok=True)
        dec_module.save(self.dec, folder / "dec.pt")
        joblib.dump({
            "split_id": self.features.split_id,
            "unit_check": self.unit_check,
            "type_checks": self.type_checks,
            "alarms": self.alarms,
        }, folder / "detectors.joblib")
        return folder

    @classmethod
    def load(cls, folder: Path, split_id: str) -> "VisionIDS":
        saved = joblib.load(folder / "detectors.joblib")
        if saved["split_id"] != split_id:
            raise RuntimeError("detectors were fitted on another "
                               "split; re-run A6")
        return cls(
            FittedFeatures.load(folder, split_id),
            saved["unit_check"], saved["type_checks"],
            dec_module.load(folder / "dec.pt"), saved["alarms"],
        )
