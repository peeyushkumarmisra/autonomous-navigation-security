# =====================================================================
# inspection/telemetry/reject.py: the "suspicious" bucket (A2)
# =====================================================================
# BIG PICTURE
#   A classifier always answers, even for a reading unlike anything
#   it has seen. This file gives the telemetry channel a way to say
#   "I don't trust this one". If the model's top probability falls
#   below a threshold set on CLEAN validation data, the reading goes
#   to SUSPICIOUS instead of getting a label. Attacks in A3 are then
#   graded by how many land in this bucket.
#
# WHAT IT DOES
#   - calibration(): checks how far the model's confidence matches
#     its real hit rate (expected calibration error, Brier score).
#   - fit_threshold(): picks the threshold so that at most
#     target_rate of clean validation rows fall below it.
#   - apply_reject(): labels each reading, or marks it SUSPICIOUS.
#   - grade(): on rows with known labels, the bucket rate, accuracy
#     on trusted rows, and errors caught vs missed.
#
# WHAT IT DOES NOT DO
#   - It never sees tampered data. The threshold comes from clean
#     validation rows only, because a real system never sees attacks
#     in advance.
#   - It does not load models or data (fit_reject.py does).
#
# PROGRAMMING STYLES
#   Functional core: every function takes arrays and returns values;
#     nothing is read, written or changed.
#   Negative space: Decisions refuses to exist if any reading below
#     the threshold carries a label, or any above it does not.
#   Design by contract: each probability row must sum to 1, and the
#     target rate must be a real fraction.
# =====================================================================

from dataclasses import dataclass

import numpy as np

SUSPICIOUS = "SUSPICIOUS"


def top_confidence(proba: np.ndarray) -> np.ndarray:
    """The highest class probability of each row."""
    proba = np.asarray(proba, dtype=float)
    if proba.ndim != 2 or proba.shape[1] < 2:
        raise ValueError("proba must be rows x classes (2 or more)")
    if not np.allclose(proba.sum(axis=1), 1.0, atol=1e-6):
        raise ValueError("each probability row must sum to 1")
    return proba.max(axis=1)


# ---------------------------------------------------------------------
# Calibration: can the confidence be read as "how sure"?
# ---------------------------------------------------------------------
@dataclass(frozen=True)
class Calibration:
    """ece: weighted gap between confidence and hit rate per bin.

    bins: (mean confidence, hit rate, rows) for each non-empty bin.
    """

    ece: float
    brier: float
    bins: tuple[tuple[float, float, int], ...]


def calibration(
    y_true, proba: np.ndarray, classes: tuple[str, ...],
    n_bins: int = 10,
) -> Calibration:
    """Compare confidence with accuracy on held-out clean rows."""
    confidence = top_confidence(proba)
    truth = np.asarray(y_true, dtype=str)
    guess = np.asarray(classes)[np.asarray(proba).argmax(axis=1)]
    hit = guess == truth
    # Equal-width bins on [0, 1]; the last bin includes 1.0.
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    which = np.clip(np.digitize(confidence, edges) - 1, 0, n_bins - 1)
    bins, ece = [], 0.0
    for b in range(n_bins):
        inside = which == b
        if inside.any():
            conf, rate = confidence[inside].mean(), hit[inside].mean()
            ece += inside.mean() * abs(conf - rate)
            bins.append((float(conf), float(rate), int(inside.sum())))
    # Brier: mean squared gap between the probabilities and the true
    # one-hot answer. Lower is better; 0 is perfect.
    onehot = (np.asarray(classes)[None, :] == truth[:, None])
    brier = float(((np.asarray(proba) - onehot) ** 2).sum(1).mean())
    return Calibration(float(ece), brier, tuple(bins))


# ---------------------------------------------------------------------
# Threshold and decisions
# ---------------------------------------------------------------------
def fit_threshold(val_proba: np.ndarray, target_rate: float) -> float:
    """Threshold from clean validation rows only.

    Rule: SUSPICIOUS if confidence < threshold. The threshold is the
    k-th lowest clean confidence, k = floor(target_rate * rows). So
    at most k clean rows sit strictly below it: the false-alarm rate
    on clean validation data never exceeds the budget. Ties at the
    threshold stay trusted, which can make the real rate lower.
    """
    if not 0.0 < target_rate < 0.5:
        raise ValueError("target_rate must be in (0, 0.5)")
    confidence = np.sort(top_confidence(val_proba))
    k = int(np.floor(target_rate * len(confidence)))
    return float(confidence[k])


@dataclass(frozen=True)
class Decisions:
    """One verdict per reading: a sub-class label or SUSPICIOUS.

    guess keeps the model's best label even for flagged rows, so a
    grader can tell a caught error from a wasted false alarm.
    """

    labels: np.ndarray
    guess: np.ndarray
    confidence: np.ndarray
    threshold: float

    def __post_init__(self) -> None:
        # Negative space: a label below the threshold, or SUSPICIOUS
        # above it, must be impossible, not just unlikely.
        below = self.confidence < self.threshold
        flagged = self.labels == SUSPICIOUS
        if not np.array_equal(below, flagged):
            raise AssertionError("label given below the threshold")
        if not np.array_equal(self.labels[~flagged],
                              self.guess[~flagged]):
            raise AssertionError("trusted label differs from guess")

    @property
    def trusted(self) -> np.ndarray:
        return self.labels != SUSPICIOUS

    @property
    def suspicious_rate(self) -> float:
        return float((~self.trusted).mean())


def apply_reject(
    proba: np.ndarray, classes: tuple[str, ...], threshold: float,
) -> Decisions:
    """Label each row, or send it to the SUSPICIOUS bucket."""
    confidence = top_confidence(proba)
    guess = np.asarray(classes, dtype=object)[proba.argmax(axis=1)]
    labels = np.where(confidence < threshold, SUSPICIOUS, guess)
    return Decisions(labels.astype(object), guess, confidence,
                     threshold)


def grade(y_true, decisions: Decisions) -> dict:
    """What the bucket did on one set of rows with known labels."""
    truth = np.asarray(y_true, dtype=object)
    wrong = decisions.guess != truth
    trusted = decisions.trusted
    return {
        "rows": int(len(truth)),
        "suspicious_rate": decisions.suspicious_rate,
        "plain_accuracy": float((~wrong).mean()),
        # Of the rows we kept, how many got the right label?
        "trusted_accuracy": (float((~wrong[trusted]).mean())
                             if trusted.any() else float("nan")),
        # Wrong guesses the bucket caught, and ones that slipped by.
        "errors_caught": int((wrong & ~trusted).sum()),
        "errors_missed": int((wrong & trusted).sum()),
    }
