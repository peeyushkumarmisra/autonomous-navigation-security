# =====================================================================
# inspection/attack/test_trickster.py: when, where, and the log
# =====================================================================
# BIG PICTURE
#   The Trickster must be random enough to be a fair test, yet
#   replayable to the last digit, and it must never tamper without
#   writing it down. These tests check all three.
#
# WHAT IT DOES
#   - make_streams: equal length, one sub-class per stream, no row
#     used twice.
#   - plan_episodes: same seed and round, same plan; other round,
#     other plan; episodes fit inside their streams.
#   - tamper_telemetry: every changed reading is logged, clean
#     streams stay clean, truth columns match the log.
#
# WHAT IT DOES NOT DO
#   No models and no real data: a fake test table is enough.
#
# PROGRAMMING STYLES
#   Negative space: clean rows must be bit-for-bit unchanged.
# =====================================================================

import numpy as np
import pandas as pd

from core.schema import SENSORS, SubClass
from inspection.attack import trickster

STRENGTHS = {"spike": (4.0,), "missing": (0.0,), "freeze": (0.0,),
             "drift": (2.0,), "noise": (1.0,)}


def fake_test_table(per_class: int = 45) -> pd.DataFrame:
    rng = np.random.default_rng(1)
    rows = []
    for sub in SubClass:
        for _ in range(per_class):
            rows.append([sub.value, *rng.uniform(10, 100, 7)])
    table = pd.DataFrame(rows, columns=["sub_class", *SENSORS])
    table.insert(0, "row_id", np.arange(len(table)) * 3)
    return table


def plan(streams, round_=0, share=0.7):
    return trickster.plan_episodes(
        [len(s) for s in streams], STRENGTHS, SENSORS, share,
        2, 6, round_=round_, seed=5,
    )


def test_streams_are_equal_and_single_class():
    table = fake_test_table()
    streams = trickster.make_streams(table, 20, seed=1)
    by_id = table.set_index("row_id")["sub_class"]
    assert all(len(s) == 20 for s in streams)
    assert all(by_id[list(s)].nunique() == 1 for s in streams)
    ids = [i for s in streams for i in s]
    assert len(ids) == len(set(ids))
    # 45 rows per class -> 2 full streams each, 5 rows left over.
    assert len(streams) == 2 * len(SubClass)


def test_plan_repeats_per_round():
    streams = trickster.make_streams(fake_test_table(), 20, seed=1)
    assert plan(streams, 0) == plan(streams, 0)
    assert plan(streams, 0) != plan(streams, 1)
    for ep in plan(streams, 0):
        assert 0 <= ep.start <= 20 - ep.length
        assert 2 <= ep.length <= 6


def test_every_change_is_logged_and_clean_stays_clean():
    table = fake_test_table()
    streams = trickster.make_streams(table, 20, seed=1)
    episodes = plan(streams)
    scale = np.full(7, 5.0)
    result = trickster.tamper_telemetry(table, streams, episodes,
                                        scale, round_=0, seed=5)
    out = result.table
    assert len(result.records) == int((out["attack"] != "").sum())
    clean = out[out["attack"] == ""]
    original = table.set_index("row_id").loc[clean["row_id"],
                                             list(SENSORS)]
    assert np.array_equal(clean[list(SENSORS)].to_numpy(),
                          original.to_numpy())
    attacked = {ep.stream for ep in episodes}
    untouched = out[~out["stream"].isin(attacked)]
    assert (untouched["attack"] == "").all()


def test_same_seed_same_tampering():
    table = fake_test_table()
    streams = trickster.make_streams(table, 20, seed=1)
    episodes = plan(streams)
    scale = np.full(7, 5.0)
    first = trickster.tamper_telemetry(table, streams, episodes, scale,
                                       round_=0, seed=5)
    again = trickster.tamper_telemetry(table, streams, episodes, scale,
                                       round_=0, seed=5)
    pd.testing.assert_frame_equal(first.table, again.table)
    assert first.records == again.records
