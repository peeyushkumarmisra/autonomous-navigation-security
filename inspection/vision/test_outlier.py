# =====================================================================
# inspection/vision/test_outlier.py: alarm lines
# =====================================================================
# BIG PICTURE
#   Every image alarm line is drawn the same way, so one set of
#   tests guards them all: the clean false-alarm budget holds, and a
#   NaN score is never an alarm and never a pass.
#
# WHAT IT DOES
#   Budget on many score sets, ties, NaN handling, bad budgets.
#
# WHAT IT DOES NOT DO
#   No detectors: scores are random or hand-made.
#
# PROGRAMMING STYLES
#   Negative space: NaN must be unchecked, not flagged.
# =====================================================================

import numpy as np
import pytest

from inspection.vision.outlier import Alarm, fit_threshold


@pytest.mark.parametrize("n", [100, 1017, 5000])
def test_clean_budget_holds(n):
    scores = np.random.default_rng(n).normal(size=n)
    alarm = Alarm("x", fit_threshold(scores, 0.01))
    rate = alarm.flags(scores).mean()
    assert 0.01 - 1 / n <= rate <= 0.01


def test_nan_is_unchecked_never_flagged():
    alarm = Alarm("x", 1.0)
    scores = np.array([np.nan, 0.5, 2.0])
    assert alarm.checked(scores).tolist() == [False, True, True]
    assert alarm.flags(scores).tolist() == [False, False, True]


def test_nan_does_not_set_the_line():
    scores = np.array([np.nan] * 50 + list(range(100)), dtype=float)
    assert fit_threshold(scores, 0.05) == 94.0


def test_bad_budget_or_no_scores_refused():
    with pytest.raises(ValueError):
        fit_threshold(np.arange(10.0), 0.0)
    with pytest.raises(ValueError, match="no clean scores"):
        fit_threshold(np.array([np.nan]), 0.01)
