# =====================================================================
# inspection/vision/clusters.py: what "normal" looks like (A6)
# =====================================================================
# BIG PICTURE
#   The image channel is a novelty detector (D21): it learns normal
#   from clean train images only and scores how badly a new image
#   fits. Two normal models answer the two questions of D20:
#     UnitCheck  "Is this the unit I am standing at?" One Gaussian
#                per known unit, in colour space. The robot knows
#                which unit it is at from the registry, so the image
#                is scored against THAT unit only. A swapped or
#                painted-over machine lands far away.
#     TypeCheck  "Is this the type of machine the registry says?"
#                A small Gaussian mixture per class, in a shape space
#                (HOG or encoder). It also covers new units, which
#                have no unit baseline yet.
#
# WHAT IT DOES
#   fit() on train points; score() returns one number per image:
#   higher means stranger. NaN means "no baseline for this unit".
#
# WHAT IT DOES NOT DO
#   No threshold (outlier.py) and no features (features.py).
#
# PROGRAMMING STYLES
#   Design by contract: score() before fit() raises; points must
#     have the dimension the model was fitted on.
#   Negative space: a unit with too few train frames gets no model,
#     and its score is NaN, never a made-up number.
# =====================================================================

import numpy as np
from sklearn.covariance import LedoitWolf
from sklearn.mixture import GaussianMixture

from inspection.settings import DETECTORS, DetectorConfig


class NotFittedError(RuntimeError):
    pass


class UnitCheck:
    """One Gaussian per known unit; score = squared Mahalanobis
    distance to the unit the robot is told it is looking at."""

    def __init__(self, cfg: DetectorConfig = DETECTORS) -> None:
        self.cfg = cfg
        self.means: dict[str, np.ndarray] = {}
        self.precisions: dict[str, np.ndarray] = {}

    def fit(self, points: np.ndarray, units) -> "UnitCheck":
        units = np.asarray(units)
        for unit in sorted(set(units)):
            inside = points[units == unit]
            if len(inside) < self.cfg.min_unit_frames:
                continue
            # Ledoit-Wolf pulls the covariance towards a simple shape,
            # so 20 frames in 10 dimensions still give a stable one.
            fit = LedoitWolf().fit(inside)
            self.means[unit] = fit.location_
            self.precisions[unit] = fit.precision_
        if not self.means:
            raise ValueError("no unit had enough frames")
        return self

    @property
    def known_units(self) -> tuple[str, ...]:
        return tuple(self.means)

    def score(self, points: np.ndarray, units) -> np.ndarray:
        if not self.means:
            raise NotFittedError("UnitCheck is not fitted")
        units = np.asarray(units)
        out = np.full(len(points), np.nan)
        for unit in set(units) & set(self.means):
            inside = units == unit
            gap = points[inside] - self.means[unit]
            out[inside] = np.einsum("ij,jk,ik->i", gap,
                                    self.precisions[unit], gap)
        return out


class TypeCheck:
    """A Gaussian mixture per class; score = minus the log-likelihood
    of the image under the class the registry claims."""

    def __init__(self, cfg: DetectorConfig = DETECTORS,
                 seed: int = 42) -> None:
        self.cfg = cfg
        self.seed = seed
        self.models: dict[str, GaussianMixture] = {}

    def fit(self, points: np.ndarray, classes, units) -> "TypeCheck":
        classes, units = np.asarray(classes), np.asarray(units)
        for name in sorted(set(classes)):
            inside = classes == name
            # One Gaussian per known design, up to a cap: BIC would
            # split designs into poses (EDA side finding, D20).
            k = min(self.cfg.max_type_components,
                    len(set(units[inside])))
            self.models[name] = GaussianMixture(
                n_components=k, covariance_type="full", n_init=3,
                reg_covar=1e-4, random_state=self.seed,
            ).fit(points[inside])
        return self

    def score(self, points: np.ndarray, classes) -> np.ndarray:
        if not self.models:
            raise NotFittedError("TypeCheck is not fitted")
        classes = np.asarray(classes)
        unknown = set(classes) - set(self.models)
        if unknown:
            raise ValueError(f"no type model for {unknown}")
        out = np.empty(len(points))
        for name in set(classes):
            inside = classes == name
            out[inside] = -self.models[name].score_samples(
                points[inside])
        return out
