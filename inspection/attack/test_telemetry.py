# =====================================================================
# inspection/attack/test_telemetry.py: the five attacks
# =====================================================================
# BIG PICTURE
#   A detector graded against an attack that did not do what it
#   claims would give a meaningless score. These tests prove each
#   attack changes exactly what it should, and nothing else.
#
# WHAT IT DOES
#   One test per attack on a small hand-made block, plus: inputs are
#   never changed, results are never negative, and the spread used
#   as the unit of strength comes from the table it is given.
#
# WHAT IT DOES NOT DO
#   No real data, no streams, no logging (see test_trickster.py).
#
# PROGRAMMING STYLES
#   Functional core: same block and seed in, same block out.
#   Negative space: untouched sensors must stay exactly equal.
# =====================================================================

import numpy as np
import pandas as pd
import pytest

from core.schema import SENSORS
from inspection.attack import telemetry as attacks

SCALE = np.full(7, 2.0)


def block(rows: int = 5) -> np.ndarray:
    return np.arange(rows * 7, dtype=float).reshape(rows, 7) + 50.0


def rng() -> np.random.Generator:
    return np.random.default_rng(0)


def others(target: int) -> list[int]:
    return [i for i in range(7) if i != target]


def test_scale_is_train_spread():
    table = pd.DataFrame({s: [1.0, 3.0] for s in SENSORS})
    assert np.allclose(attacks.sensor_scale(table), 1.0)


def test_scale_refuses_flat_sensor():
    table = pd.DataFrame({s: [1.0, 1.0] for s in SENSORS})
    with pytest.raises(ValueError, match="spread"):
        attacks.sensor_scale(table)


def test_noise_moves_every_sensor_by_about_strength():
    out = attacks.noise(block(2000), SCALE, 1.0, 0, rng())
    spread = (out - block(2000)).std(axis=0)
    assert np.allclose(spread, 2.0, rtol=0.1)


def test_drift_grows_on_target_only():
    out = attacks.drift(block(), SCALE, 3.0, 2, rng())
    gap = np.abs(out[:, 2] - block()[:, 2])
    assert np.all(np.diff(gap) > 0)
    assert gap[-1] == pytest.approx(6.0)
    assert np.array_equal(out[:, others(2)], block()[:, others(2)])


def test_freeze_holds_first_value():
    out = attacks.freeze(block(), SCALE, 0.0, 4, rng())
    assert (out[:, 4] == block()[0, 4]).all()
    assert np.array_equal(out[:, others(4)], block()[:, others(4)])


def test_spike_jumps_by_strength():
    out = attacks.spike(block(), SCALE, 4.0, 1, rng())
    assert np.allclose(np.abs(out[:, 1] - block()[:, 1]), 8.0)
    assert np.array_equal(out[:, others(1)], block()[:, others(1)])


def test_missing_blanks_the_target():
    out = attacks.missing(block(), SCALE, 0.0, 6, rng())
    assert np.isnan(out[:, 6]).all()
    assert not np.isnan(out[:, others(6)]).any()


@pytest.mark.parametrize("name", list(attacks.ATTACKS))
def test_input_untouched_and_never_negative(name):
    small = np.zeros((4, 7))
    copy = small.copy()
    out = attacks.ATTACKS[name](small, SCALE, 8.0, 3, rng())
    assert np.array_equal(small, copy)
    assert not (out < 0).any()
