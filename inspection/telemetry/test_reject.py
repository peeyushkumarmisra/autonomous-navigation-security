# =====================================================================
# inspection/telemetry/test_reject.py: tests for the reject option
# =====================================================================
# BIG PICTURE
#   The bucket is where attacks will be caught in A3/A4, and where
#   clean readings cost false alarms. These tests prove the budget
#   holds on clean data, that no label is ever given below the
#   threshold, and that the calibration and grading maths are right.
#
# WHAT IT DOES
#   - fit_threshold: clean false alarms never exceed the budget,
#     ties stay trusted, a bad budget is refused.
#   - apply_reject / Decisions: no label below the threshold, ever.
#   - calibration: zero error when perfect, the right gap when
#     over-confident.
#   - grade: caught vs missed errors on a hand-made case.
#
# WHAT IT DOES NOT DO
#   No models and no files: probabilities are made up, so every
#   right answer is known in advance.
#
# PROGRAMMING STYLES
#   Negative space: one test plants a label below the threshold and
#     expects Decisions to refuse to exist.
# =====================================================================

import numpy as np
import pytest

from inspection.telemetry import reject
from inspection.telemetry.reject import SUSPICIOUS

CLASSES = ("a", "b", "c")


def random_proba(rows: int, seed: int = 0) -> np.ndarray:
    """Random probability rows that each sum to 1."""
    return np.random.default_rng(seed).dirichlet([1, 1, 1], rows)


def test_rows_must_sum_to_one():
    with pytest.raises(ValueError, match="sum to 1"):
        reject.top_confidence(np.array([[0.5, 0.2, 0.2]]))


@pytest.mark.parametrize("rows", [100, 1000, 9999])
def test_clean_false_alarms_stay_within_budget(rows):
    proba = random_proba(rows)
    threshold = reject.fit_threshold(proba, 0.01)
    rate = (reject.top_confidence(proba) < threshold).mean()
    assert rate <= 0.01
    # Distinct confidences: the budget is used up, not wasted.
    assert rate >= 0.01 - 1 / rows


def test_ties_at_the_top_stay_trusted():
    proba = np.tile([1.0, 0.0, 0.0], (50, 1))
    threshold = reject.fit_threshold(proba, 0.05)
    decisions = reject.apply_reject(proba, CLASSES, threshold)
    assert decisions.suspicious_rate == 0.0


@pytest.mark.parametrize("rate", [0.0, 0.5, -0.1])
def test_bad_budget_is_refused(rate):
    with pytest.raises(ValueError):
        reject.fit_threshold(random_proba(10), rate)


def test_no_label_below_threshold():
    proba = random_proba(500)
    decisions = reject.apply_reject(proba, CLASSES, 0.6)
    flagged = decisions.labels == SUSPICIOUS
    assert (decisions.confidence[flagged] < 0.6).all()
    assert (decisions.confidence[~flagged] >= 0.6).all()
    assert set(decisions.labels[~flagged]) <= set(CLASSES)


def test_planted_label_below_threshold_is_refused():
    with pytest.raises(AssertionError, match="below the threshold"):
        reject.Decisions(
            labels=np.array(["a"], dtype=object),
            guess=np.array(["a"], dtype=object),
            confidence=np.array([0.3]), threshold=0.5,
        )


def test_perfect_model_is_perfectly_calibrated():
    proba = np.tile([1.0, 0.0, 0.0], (10, 1))
    check = reject.calibration(["a"] * 10, proba, CLASSES)
    assert check.ece == 0.0
    assert check.brier == 0.0


def test_overconfident_model_shows_the_gap():
    # Always 90% sure of "a", but right only half the time.
    proba = np.tile([0.9, 0.05, 0.05], (10, 1))
    check = reject.calibration(["a", "b"] * 5, proba, CLASSES)
    assert check.ece == pytest.approx(0.4)
    assert check.bins == ((pytest.approx(0.9), 0.5, 10),)


def test_grade_counts_caught_and_missed_errors():
    proba = np.array([
        [0.95, 0.03, 0.02],   # right, trusted
        [0.90, 0.05, 0.05],   # wrong, trusted  -> missed
        [0.40, 0.35, 0.25],   # wrong, flagged  -> caught
        [0.45, 0.30, 0.25],   # right, flagged  -> false alarm
    ])
    decisions = reject.apply_reject(proba, CLASSES, 0.5)
    result = reject.grade(["a", "b", "c", "a"], decisions)
    assert result["suspicious_rate"] == 0.5
    assert result["errors_caught"] == 1
    assert result["errors_missed"] == 1
    assert result["trusted_accuracy"] == 0.5
    assert result["plain_accuracy"] == 0.5
