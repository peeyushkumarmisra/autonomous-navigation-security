# =====================================================================
# inspection/telemetry/test_ids.py: tests for ids.py
# =====================================================================
# BIG PICTURE
#   The watchman is what the robot actually runs. These tests prove
#   a blank reading is flagged and never labelled, a normal reading
#   passes, and a model cannot be paired with a threshold from
#   another split.
#
# WHAT IT DOES
#   Builds a small RF on synthetic clouds (as in the models tests),
#   then checks screen() and load().
#
# WHAT IT DOES NOT DO
#   No real data and no attacks.
#
# PROGRAMMING STYLES
#   Negative space: a blank reading must come out SUSPICIOUS.
#   Design by contract: a split mismatch must stop load().
# =====================================================================

import json

import numpy as np
import pandas as pd
import pytest

from core.schema import SENSORS, SubClass
from inspection.telemetry.ids import TelemetryIDS
from inspection.telemetry.models import ModelKind, TelemetryModel
from inspection.telemetry.reject import SUSPICIOUS


def clouds(per_class: int = 30) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    parts = []
    for i, sub in enumerate(SubClass):
        values = 10.0 * i + rng.normal(0, 1, (per_class, 7))
        part = pd.DataFrame(values, columns=list(SENSORS))
        part["sub_class"] = sub.value
        parts.append(part)
    return pd.concat(parts, ignore_index=True)


@pytest.fixture
def watchman() -> tuple[TelemetryIDS, pd.DataFrame]:
    table = clouds()
    model = TelemetryModel(ModelKind.RF, seed=0)
    model.fit(table, table["sub_class"], "split-a")
    return TelemetryIDS(model, threshold=0.6), table


def test_normal_readings_pass(watchman):
    ids, table = watchman
    decisions = ids.screen(table)
    assert decisions.trusted.mean() > 0.95
    kept = decisions.labels[decisions.trusted]
    assert (kept == table["sub_class"].to_numpy()[decisions.trusted]
            ).all()


def test_blank_reading_is_suspicious_not_an_error(watchman):
    ids, table = watchman
    table.loc[[0, 5], "temp_c"] = np.nan
    decisions = ids.screen(table)
    assert list(decisions.labels[[0, 5]]) == [SUSPICIOUS, SUSPICIOUS]
    assert list(decisions.confidence[[0, 5]]) == [0.0, 0.0]


def test_bad_threshold_refused(watchman):
    ids, _ = watchman
    with pytest.raises(ValueError):
        TelemetryIDS(ids.model, threshold=1.5)


def test_load_refuses_split_mismatch(watchman, tmp_path):
    ids, _ = watchman
    ids.model.save(tmp_path / "rf.joblib")
    (tmp_path / "thresholds.json").write_text(json.dumps(
        {"split_id": "split-b", "thresholds": {"rf": 0.6}}
    ))
    with pytest.raises(RuntimeError, match="different splits"):
        TelemetryIDS.load(ModelKind.RF, tmp_path)


def test_load_pairs_model_and_threshold(watchman, tmp_path):
    ids, table = watchman
    ids.model.save(tmp_path / "rf.joblib")
    (tmp_path / "thresholds.json").write_text(json.dumps(
        {"split_id": "split-a", "thresholds": {"rf": 0.6}}
    ))
    loaded = TelemetryIDS.load(ModelKind.RF, tmp_path)
    assert loaded.threshold == 0.6
    assert np.array_equal(loaded.screen(table).labels,
                          ids.screen(table).labels)
