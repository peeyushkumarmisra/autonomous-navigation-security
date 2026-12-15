# =====================================================================
# inspection/attack/telemetry.py: the five telemetry attacks
# =====================================================================
# BIG PICTURE
#   The Trickster's toolbox for the telemetry channel. Each attack
#   takes the readings of one episode (rows x 7 sensors) and returns
#   a tampered copy. trickster.py decides WHEN and WHERE; this file
#   only knows HOW.
#
# WHAT IT DOES
#   noise    every sensor gets random Gaussian noise
#   drift    one sensor slides away, a little more each reading
#   freeze   one sensor sticks at its first value (a stuck sensor)
#   spike    one sensor jumps by a fixed amount, up or down
#   missing  one sensor goes blank (NaN), like a lost packet
#   Strength is in units of that sensor's spread on TRAIN data.
#   Results are clipped at 0: a negative mass or temperature would
#   be an easy giveaway, and a real attacker would avoid it.
#
# WHAT IT DOES NOT DO
#   It never changes its input, never logs, never picks rows.
#
# PROGRAMMING STYLES
#   Functional core: pure functions of (block, scale, strength,
#     target, rng); the same rng state gives the same output.
#   Type-driven design: one signature for all attacks, so the
#     Trickster can call any of them from the ATTACKS table.
# =====================================================================

from typing import Callable

import numpy as np
import pandas as pd

from core.schema import SENSORS

Attack = Callable[
    [np.ndarray, np.ndarray, float, int, np.random.Generator],
    np.ndarray,
]


def sensor_scale(train: pd.DataFrame) -> np.ndarray:
    """Spread of each sensor on TRAIN rows: the unit of strength."""
    scale = train[list(SENSORS)].to_numpy(dtype=float).std(axis=0)
    if not (scale > 0).all():
        raise ValueError("a sensor has no spread on train data")
    return scale


def _clip(block: np.ndarray) -> np.ndarray:
    return np.clip(block, 0.0, None)


def noise(block, scale, strength, target, rng):
    shaken = block + rng.normal(0.0, 1.0, block.shape) * (
        strength * scale
    )
    return _clip(shaken)


def drift(block, scale, strength, target, rng):
    out = block.copy()
    # Ramp from one step in to the full offset at the last reading.
    steps = np.arange(1, len(block) + 1) / len(block)
    sign = rng.choice([-1.0, 1.0])
    out[:, target] += sign * strength * scale[target] * steps
    return _clip(out)


def freeze(block, scale, strength, target, rng):
    out = block.copy()
    out[:, target] = block[0, target]
    return out


def spike(block, scale, strength, target, rng):
    out = block.copy()
    sign = rng.choice([-1.0, 1.0], size=len(block))
    out[:, target] += sign * strength * scale[target]
    return _clip(out)


def missing(block, scale, strength, target, rng):
    out = block.copy()
    out[:, target] = np.nan
    return out


ATTACKS: dict[str, Attack] = {
    "noise": noise,
    "drift": drift,
    "freeze": freeze,
    "spike": spike,
    "missing": missing,
}
