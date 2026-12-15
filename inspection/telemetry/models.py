# =====================================================================
# inspection/telemetry/models.py: the two telemetry watchmen
# =====================================================================
# BIG PICTURE
#   At each asset the robot reads 7 sensors. These models learn what
#   each of the 7 sub-classes looks like on CLEAN data. Step 4 then
#   uses their confidence to send odd readings to a "suspicious"
#   bucket. Two models (random forest vs RBF-SVM) so the project can
#   later ask which one holds up better under attack.
#
# WHAT IT DOES
#   - Builds a pipeline: scaler -> model. The scaler is inside the
#     pipeline, so it is fitted on train only and saved in the same
#     file as the model. The two can never be mixed up.
#   - Accepts only a table with exactly the 7 sensor columns. Flags
#     and risk_index cannot get in by accident.
#   - Refuses blanks and infinities. Never fills them.
#   - Predicts with argmax of the probabilities, so the label and the
#     confidence Step 4 uses always agree.
#   - Saves and loads the model with the split ID it was trained on.
#
# WHAT IT DOES NOT DO
#   - It does not load data, split it or grade it (train.py does).
#   - It does not decide "suspicious". That is Step 4 (reject.py).
#   - It does not tune settings; they come from config.
#
# PROGRAMMING STYLES
#   Design by contract: predict before fit raises; probabilities must
#     sum to 1; a loaded file must match the features and the
#     scikit-learn version it was saved with.
#   Type-driven design: ModelKind names the two models; the input is
#     a DataFrame whose column names are checked, not a bare array.
#   Fail fast: a bad input raises at the door with the reason.
# =====================================================================

import sklearn
import joblib
import numpy as np
import pandas as pd

from enum import StrEnum
from pathlib import Path
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from core import config
from core.schema import SENSORS, SubClass

# The only inputs a telemetry model ever sees.
FEATURES: tuple[str, ...] = SENSORS

class ModelKind(StrEnum):
    RF = "rf"
    SVM = "svm"

class NotFittedError(RuntimeError):
    """A model was asked to predict before it learned anything."""

def check_features(table: pd.DataFrame) -> np.ndarray:
    """Return the 7 sensors as floats, or raise with the reason."""
    if not isinstance(table, pd.DataFrame):
        raise TypeError("telemetry input must be a pandas DataFrame")
    missing                 = [c for c in FEATURES if c not in table.columns]
    if missing:
        raise ValueError(f"missing sensor columns: {missing}")
    # Extra columns are ignored ON PURPOSE by selecting FEATURES: a
    # full table with flags in it is fine, the flags just never pass.
    values                  = table[list(FEATURES)].to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError(
            "blank or infinite sensor value: rejected, never filled"
        )
    return values

def _build(kind: ModelKind, seed: int,settings: config.TelemetryModelConfig
) -> Pipeline:
    if kind is ModelKind.RF:
        model                   = RandomForestClassifier(
            n_estimators        = settings.rf_trees,
            class_weight        = settings.class_weight,
            random_state        = seed,
            n_jobs              = -1,
        )
    else:
        # probability=True: Step 4 needs a confidence per class.
        model = SVC(
            kernel              = "rbf",
            C                   = settings.svm_c,
            gamma               = settings.svm_gamma,
            class_weight        = settings.class_weight,
            probability         = True,
            random_state        = seed,
        )
    # The forest does not need scaling, but both get the same
    # pipeline so the comparison changes only the model.
    return Pipeline([("scaler", StandardScaler()), ("model", model)])

class TelemetryModel:
    """One fitted pipeline plus what it needs to stay honest."""

    def __init__(self, kind: ModelKind, seed: int = config.SEED,
        settings: config.TelemetryModelConfig = config.TELEMETRY_MODEL,
    ) -> None:
        self.kind               = ModelKind(kind)
        self.seed               = seed
        self.pipeline           = _build(self.kind, seed, settings)
        self.split_id: str | None = None
        self._fitted            = False

    @property
    def classes(self) -> tuple[str, ...]:
        self._require_fitted()
        return tuple(str(c) for c in self.pipeline.classes_)

    def _require_fitted(self) -> None:
        if not self._fitted:
            raise NotFittedError(f"{self.kind} model is not fitted")

    def fit(self, table: pd.DataFrame, labels: pd.Series, split_id: str
    ) -> "TelemetryModel":
        """Fit scaler and model on TRAIN rows only."""
        values                  = check_features(table)
        labels                  = np.asarray(labels, dtype=str)
        unknown                 = set(labels) - {s.value for s in SubClass}
        if unknown:
            raise ValueError(f"unknown sub-class labels: {unknown}")
        if len(labels) != len(values):
            raise ValueError("one label per row is required")
        self.pipeline.fit(values, labels)
        self.split_id           = split_id
        self._fitted            = True
        return self

    def predict_proba(self, table: pd.DataFrame) -> np.ndarray:
        """One row per reading, one column per class in .classes."""
        self._require_fitted()
        proba                   = self.pipeline.predict_proba(check_features(table))
        # Contract: each row is a probability distribution.
        if not np.allclose(proba.sum(axis=1), 1.0, atol=1e-6):
            raise ArithmeticError("probabilities do not sum to 1")
        return proba

    def predict(self, table: pd.DataFrame) -> np.ndarray:
        """
        Label with the highest probability.

        Not pipeline.predict(): an SVM's own vote can disagree with
        its probabilities. Step 4 trusts a label by its probability,
        so the label must come from the same numbers.
        """
        proba                   = self.predict_proba(table)
        return np.asarray(self.classes)[proba.argmax(axis=1)]

    def save(self, path: Path) -> Path:
        self._require_fitted()
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({
            "kind"              : self.kind.value,
            "seed"              : self.seed,
            "features"          : FEATURES,
            "split_id"          : self.split_id,
            "sklearn"           : sklearn.__version__,
            "pipeline"          : self.pipeline,
        }, path)
        return path

    @classmethod
    def load(cls, path: Path) -> "TelemetryModel":
        saved                   = joblib.load(path)
        # A pickle from another scikit-learn version can load and
        # still give wrong answers, so refuse it instead.
        if saved["sklearn"]    != sklearn.__version__:
            raise RuntimeError(
                f"{path.name} saved with scikit-learn "
                f"{saved['sklearn']}, running {sklearn.__version__}"
            )
        if tuple(saved["features"]) != FEATURES:
            raise ValueError(f"{path.name} uses other features")
        model                   = cls(ModelKind(saved["kind"]), saved["seed"])
        model.pipeline          = saved["pipeline"]
        model.split_id          = saved["split_id"]
        model._fitted           = True
        return model
