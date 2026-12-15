# =====================================================================
# inspection/vision/features.py: feature spaces and the bar (A5)
# =====================================================================
# BIG PICTURE
#   Raw features are long (192 colour, 1,764 HOG, 32 encoder numbers)
#   and on different scales. Each is squeezed into a small space that
#   the detectors (A6) can model with Gaussians. The squeeze is
#   FITTED, so it is fitted on train images only. This file also
#   grades each feature on the bar fixed in Step 0, so "is the
#   encoder better than HOG?" has one honest answer.
#
# WHAT IT DOES
#   - Kind: colour (unit check), hog and encoder (type check).
#   - FittedFeatures: scaler + PCA per kind, fitted on train, plus
#     the encoder. transform() turns any images into all spaces.
#   - bar_grades(): class signal that carries over to unseen units
#     (probe on held-out units) and how well k = 5 clusters match
#     the 5 classes (ARI, matched accuracy).
#
# WHAT IT DOES NOT DO
#   - It does not detect anything (clusters.py and outlier.py do).
#   - Labels never shape a feature; they are only used in
#     bar_grades() to grade it.
#
# PROGRAMMING STYLES
#   Design by contract: transform() before fit raises; a loaded
#     bundle must belong to the current split.
#   Type-driven design: Kind names the three feature spaces.
#   Functional core: bar_grades() is pure.
# =====================================================================

from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

import joblib
import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    adjusted_rand_score,
    balanced_accuracy_score,
    normalized_mutual_info_score,
)
from sklearn.metrics.cluster import contingency_matrix
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

from inspection.settings import BAR, FEATURES
from inspection.vision import encoder as enc
from inspection.vision import handcrafted as hc


class Kind(StrEnum):
    COLOUR = "colour"
    HOG = "hog"
    ENCODER = "encoder"


# Unit check: colour, 10 plain numbers (EDA C9). Type checks: 10
# whitened numbers, the same size for HOG and the encoder, so the
# comparison changes only the feature.
SPACE = {
    Kind.COLOUR: (FEATURES.unit_pca, False),
    Kind.HOG: (FEATURES.type_pca, True),
    Kind.ENCODER: (FEATURES.type_pca, True),
}


def raw(images: np.ndarray, kind: Kind,
        model: enc.Encoder | None = None) -> np.ndarray:
    """Images -> the long raw feature vector of one kind."""
    if kind is Kind.COLOUR:
        return hc.colour_histogram(images)
    if kind is Kind.HOG:
        return hc.hog_features(images)
    if model is None:
        raise ValueError("the encoder kind needs a trained encoder")
    return enc.embed(model, hc.grey_crops(images, model.cfg.crop_size))


def fit_space(points: np.ndarray, kind: Kind, seed: int) -> Pipeline:
    size, whiten = SPACE[kind]
    return make_pipeline(
        StandardScaler(),
        PCA(n_components=size, whiten=whiten, random_state=seed),
    ).fit(points)


@dataclass
class FittedFeatures:
    """All feature spaces, fitted on one split's train images."""

    spaces: dict[Kind, Pipeline]
    encoder: enc.Encoder
    split_id: str

    @classmethod
    def fit(cls, train_images: np.ndarray, model: enc.Encoder,
            split_id: str, seed: int) -> "FittedFeatures":
        spaces = {k: fit_space(raw(train_images, k, model), k, seed)
                  for k in Kind}
        return cls(spaces, model, split_id)

    def transform(self, images: np.ndarray) -> dict[Kind, np.ndarray]:
        return {k: self.spaces[k].transform(raw(images, k,
                                                self.encoder))
                for k in Kind}

    def save(self, folder: Path) -> Path:
        folder.mkdir(parents=True, exist_ok=True)
        enc.save(self.encoder, folder / "encoder.pt")
        joblib.dump({"spaces": self.spaces, "split_id": self.split_id},
                    folder / "spaces.joblib")
        return folder

    @classmethod
    def load(cls, folder: Path, split_id: str) -> "FittedFeatures":
        saved = joblib.load(folder / "spaces.joblib")
        if saved["split_id"] != split_id:
            raise RuntimeError("features were fitted on another split;"
                               " re-run A5")
        return cls(saved["spaces"], enc.load(folder / "encoder.pt"),
                   saved["split_id"])


def matched_accuracy(truth, clusters) -> float:
    """Best one-to-one pairing of clusters and classes."""
    table = contingency_matrix(truth, clusters)
    rows, cols = linear_sum_assignment(-table)
    return float(table[rows, cols].sum() / table.sum())


def bar_grades(train_points: np.ndarray, train_classes, train_units,
               new_points: np.ndarray, new_classes,
               seed: int) -> dict:
    """Grade one feature space on the Step 0 bar. Pure.

    unit_cv:   probe trained on some train units, scored on the
               other train units (5 folds, grouped by unit).
    new_units: probe trained on all train images, scored on the
               held-out new units, which nothing has ever fitted on.
    """
    probe = make_pipeline(StandardScaler(),
                          LogisticRegression(max_iter=3000))
    by_unit = cross_val_predict(probe, train_points, train_classes,
                                groups=train_units, cv=GroupKFold(5))
    probe.fit(train_points, train_classes)
    clusters = KMeans(n_clusters=5, n_init=10,
                      random_state=seed).fit_predict(train_points)
    grades = {
        "unit_cv": balanced_accuracy_score(train_classes, by_unit),
        "new_units": balanced_accuracy_score(
            new_classes, probe.predict(new_points)),
        "ari": adjusted_rand_score(train_classes, clusters),
        "matched_accuracy": matched_accuracy(train_classes, clusters),
        "nmi_vs_unit": normalized_mutual_info_score(train_units,
                                                    clusters),
    }
    grades = {k: float(v) for k, v in grades.items()}
    grades["passes_bar"] = bool(
        grades["unit_cv"] >= BAR.unit_split
        and grades["ari"] >= BAR.ari
        and grades["matched_accuracy"] >= BAR.matched_accuracy
    )
    return grades
