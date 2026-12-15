# =====================================================================
# inspection/telemetry/ids.py: the Telemetry Watchman, assembled
# =====================================================================
# BIG PICTURE
#   Steps 3 and 4 made a model and a threshold. This file joins them
#   into the one object the robot uses at each asset: readings in,
#   one decision per reading out (a sub-class, or SUSPICIOUS). A4
#   grades it against attacks, and the Verdict (A8) calls it.
#
# WHAT IT DOES
#   - Loads a saved model and its threshold, and refuses the pair if
#     they come from different splits.
#   - screen(): a reading with a blank or impossible value is
#     SUSPICIOUS at once (input check). Every other reading goes
#     through the model and the reject option.
#
# WHAT IT DOES NOT DO
#   - It does not train or set thresholds (Steps 3 and 4 do).
#   - It never fills a blank. A blank is evidence, not a gap.
#
# PROGRAMMING STYLES
#   Design by contract: the model and threshold must share a split.
#   Negative space: no reading with a blank ever gets a label; the
#     Decisions type from reject.py enforces "no label below the
#     threshold", and a blank gets confidence 0.
# =====================================================================

import json
from pathlib import Path

import numpy as np
import pandas as pd

from inspection.telemetry import reject
from inspection.telemetry.models import (
    FEATURES,
    ModelKind,
    TelemetryModel,
)


class TelemetryIDS:
    """One model plus its clean-data threshold."""

    def __init__(self, model: TelemetryModel, threshold: float):
        if not 0.0 < threshold <= 1.0:
            raise ValueError("threshold must be a probability")
        self.model = model
        self.threshold = threshold

    @classmethod
    def load(cls, kind: ModelKind, model_dir: Path) -> "TelemetryIDS":
        model = TelemetryModel.load(model_dir / f"{kind.value}.joblib")
        saved = json.loads((model_dir / "thresholds.json").read_text())
        if saved["split_id"] != model.split_id:
            raise RuntimeError("model and threshold come from "
                               "different splits; re-run Step 4")
        return cls(model, float(saved["thresholds"][kind.value]))

    def screen(self, table: pd.DataFrame) -> reject.Decisions:
        """One decision per reading, in the order given."""
        values = table[list(FEATURES)].to_numpy(dtype=float)
        valid = np.isfinite(values).all(axis=1)
        confidence = np.zeros(len(table))
        guess = np.full(len(table), reject.SUSPICIOUS, dtype=object)
        if valid.any():
            proba = self.model.predict_proba(table[valid])
            confidence[valid] = reject.top_confidence(proba)
            classes = np.asarray(self.model.classes, dtype=object)
            guess[valid] = classes[proba.argmax(axis=1)]
        labels = np.where(confidence < self.threshold,
                          reject.SUSPICIOUS, guess).astype(object)
        return reject.Decisions(labels, guess, confidence,
                                self.threshold)
