# =====================================================================
# inspection/vision/test_clusters.py: the unit and type checks
# =====================================================================
# BIG PICTURE
#   The two normal models must score a frame that fits as normal and
#   a frame that does not as strange, and must say "no baseline"
#   instead of guessing when they know nothing about a unit.
#
# WHAT IT DOES
#   - UnitCheck: own unit scores low, a swapped unit scores high, a
#     tiny unit has no model, an unknown unit scores NaN.
#   - TypeCheck: the claimed class scores its own points better than
#     another class's points; an unknown class is refused.
#   - Both refuse to score before fit.
#
# WHAT IT DOES NOT DO
#   No images, no thresholds: points are made by hand.
#
# PROGRAMMING STYLES
#   Negative space: NaN, never a made-up number, for unknown units.
# =====================================================================

import numpy as np
import pytest

from inspection.vision.clusters import (
    NotFittedError,
    TypeCheck,
    UnitCheck,
)


def cloud(centre: float, n: int, seed: int) -> np.ndarray:
    return np.random.default_rng(seed).normal(centre, 1.0, (n, 4))


def unit_data():
    points = np.concatenate([cloud(0, 40, 0), cloud(8, 40, 1),
                             cloud(20, 5, 2)])
    units = ["U-A"] * 40 + ["U-B"] * 40 + ["U-C"] * 5
    return points, units


def test_own_unit_is_close_swapped_unit_is_far():
    check = UnitCheck().fit(*unit_data())
    own = check.score(cloud(0, 10, 3), ["U-A"] * 10)
    swapped = check.score(cloud(8, 10, 4), ["U-A"] * 10)
    assert own.max() < swapped.min()


def test_tiny_and_unknown_units_have_no_baseline():
    check = UnitCheck().fit(*unit_data())
    assert check.known_units == ("U-A", "U-B")
    scores = check.score(cloud(0, 2, 5), ["U-C", "U-Z"])
    assert np.isnan(scores).all()


def test_type_check_prefers_the_claimed_class():
    points = np.concatenate([cloud(0, 60, 0), cloud(10, 60, 1)])
    classes = ["plc"] * 60 + ["cnc"] * 60
    units = ["P1", "P2"] * 30 + ["C1", "C2"] * 30
    check = TypeCheck(seed=0).fit(points, classes, units)
    fits = check.score(cloud(0, 10, 2), ["plc"] * 10)
    wrong = check.score(cloud(0, 10, 2), ["cnc"] * 10)
    assert fits.max() < wrong.min()
    with pytest.raises(ValueError, match="no type model"):
        check.score(cloud(0, 1, 3), ["drone"])


def test_score_before_fit_is_refused():
    with pytest.raises(NotFittedError):
        UnitCheck().score(cloud(0, 1, 0), ["U-A"])
    with pytest.raises(NotFittedError):
        TypeCheck().score(cloud(0, 1, 0), ["plc"])
