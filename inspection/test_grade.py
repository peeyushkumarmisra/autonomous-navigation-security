# =====================================================================
# inspection/test_grade.py: tests for inspection/grade.py
# =====================================================================
# BIG PICTURE
#   Every headline number of Project A comes out of grade.py. These
#   tests feed it tiny cases whose answers can be worked out by hand,
#   so a wrong grade cannot hide behind a big table.
#
# WHAT IT DOES
#   One stream of 6 items with one 3-item episode, flagged by hand;
#   checks detection rate, false-alarm rate, per-attack rates,
#   caught/missed episodes and delay. Plus misaligned inputs fail.
#
# WHAT IT DOES NOT DO
#   No models, no attacks, no files.
#
# PROGRAMMING STYLES
#   Functional core: pure functions, known answers.
# =====================================================================

import numpy as np
import pandas as pd
import pytest

from inspection import grade


def truth() -> pd.DataFrame:
    # Stream 0: positions 2, 3, 4 hit by spike (episode 0).
    # Stream 1: position 1 hit by missing (episode 1).
    return pd.DataFrame({
        "round": 0,
        "stream": [0, 0, 0, 0, 0, 0, 1, 1],
        "position": [0, 1, 2, 3, 4, 5, 0, 1],
        "attack": ["", "", "spike", "spike", "spike", "", "",
                   "missing"],
        "strength": [0, 0, 4, 4, 4, 0, 0, 0.0],
        "episode": [-1, -1, 0, 0, 0, -1, -1, 1],
    })


FLAGS = np.array([0, 1, 0, 1, 1, 0, 0, 0], dtype=bool)


def test_summary_counts_by_hand():
    result = grade.summary(FLAGS, truth())
    assert result["tampered"] == 4
    assert result["detection_rate"] == pytest.approx(2 / 4)
    assert result["false_alarm_rate"] == pytest.approx(1 / 4)


def test_by_attack():
    table = grade.by_attack(FLAGS, truth()).set_index("attack")
    assert table.loc["spike", "detection_rate"] == pytest.approx(2 / 3)
    assert table.loc["missing", "detection_rate"] == 0.0
    assert table.loc["spike", "items"] == 3


def test_by_episode_caught_and_delay():
    table = grade.by_episode(FLAGS, truth()).set_index("episode")
    # Spike starts at position 2, first flag at 3: delay 1.
    assert bool(table.loc[0, "caught"])
    assert table.loc[0, "delay"] == 1
    assert not bool(table.loc[1, "caught"])
    assert np.isnan(table.loc[1, "delay"])


def test_misaligned_inputs_fail():
    with pytest.raises(ValueError, match="one flag"):
        grade.summary(FLAGS[:3], truth())
    with pytest.raises(ValueError, match="lacks"):
        grade.summary(FLAGS, truth().drop(columns=["episode"]))
