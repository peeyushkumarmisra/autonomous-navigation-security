# =====================================================================
# inspection/telemetry/test_models.py: tests for models.py
# =====================================================================
# BIG PICTURE
#   The telemetry models are the base that Step 4 and every attack
#   test build on. These tests prove their contracts: no predicting
#   before fitting, no blanks, no shortcut columns, probabilities
#   that sum to 1, and a saved file that loads back the same model.
#
# WHAT IT DOES
#   Runs each test on both models (RF and SVM) with small synthetic
#   data: 7 well-separated clouds, one per sub-class.
#
# WHAT IT DOES NOT DO
#   No real data and no grading; train.py and its test do that.
#
# PROGRAMMING STYLES
#   Design by contract: each contract gets one test that breaks it.
#   Negative space: changing risk_index or the flags must not change
#     a single prediction, proving they never reach the model.
# =====================================================================

import pytest
import joblib
import numpy as np
import pandas as pd

from core.schema import SubClass
from inspection.telemetry.models import (
    FEATURES,
    ModelKind,
    NotFittedError,
    TelemetryModel,
)


KINDS = list(ModelKind)

def blob_table(per_class: int = 40, seed: int = 0) -> pd.DataFrame:
    """7 tight clouds of sensor readings, one per sub-class."""
    rng                         = np.random.default_rng(seed)
    frames                      = []
    for i, sub in enumerate(SubClass):
        centre                  = np.full(len(FEATURES), 10.0 * i)
        values                  = centre + rng.normal(0, 1, (per_class, len(FEATURES)))
        frame                   = pd.DataFrame(values, columns=list(FEATURES))
        frame["sub_class"]      = sub.value
        frame["risk_index"]     = rng.uniform(0, 5000, per_class)
        frame["in_motion"]      = rng.integers(0, 2, per_class).astype(bool)
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)

def fitted(kind: ModelKind) -> tuple[TelemetryModel, pd.DataFrame]:
    table                       = blob_table()
    model                       = TelemetryModel(kind, seed=1)
    return model.fit(table, table["sub_class"], "test-split"), table

@pytest.mark.parametrize("kind", KINDS)
def test_predict_before_fit_fails(kind):
    with pytest.raises(NotFittedError):
        TelemetryModel(kind).predict(blob_table())

@pytest.mark.parametrize("kind", KINDS)
def test_learns_seven_subclasses(kind):
    model, table                = fitted(kind)
    assert len(model.classes) == 7
    accuracy                    = (model.predict(table) == table["sub_class"]).mean()
    assert accuracy > 0.95

@pytest.mark.parametrize("kind", KINDS)
def test_probabilities_sum_to_one(kind):
    model, table                = fitted(kind)
    proba                       = model.predict_proba(table)
    assert proba.shape == (len(table), 7)
    assert np.allclose(proba.sum(axis=1), 1.0)

@pytest.mark.parametrize("kind", KINDS)
def test_label_is_argmax_of_probability(kind):
    model, table                = fitted(kind)
    proba                       = model.predict_proba(table)
    expected                    = np.asarray(model.classes)[proba.argmax(axis=1)]
    assert (model.predict(table) == expected).all()

@pytest.mark.parametrize("kind", KINDS)
def test_blank_is_rejected_not_filled(kind):
    model, table                = fitted(kind)
    table.loc[0, "noise_db"]    = np.nan
    with pytest.raises(ValueError, match="never filled"):
        model.predict(table)
    with pytest.raises(ValueError, match="never filled"):
        TelemetryModel(kind).fit(table, table["sub_class"], "x")

@pytest.mark.parametrize("kind", KINDS)
def test_missing_sensor_column_fails(kind):
    model, table                = fitted(kind)
    with pytest.raises(ValueError, match="missing"):
        model.predict(table.drop(columns=["mass_kg"]))

@pytest.mark.parametrize("kind", KINDS)
def test_shortcut_columns_never_reach_the_model(kind):
    model, table                = fitted(kind)
    before                      = model.predict_proba(table)
    changed                     = table.assign(
        risk_index              = table["risk_index"].to_numpy()[::-1],
        in_motion               =~ table["in_motion"],
    )
    assert np.array_equal(before, model.predict_proba(changed))

def test_unknown_label_fails():
    table                       = blob_table()
    labels                      = table["sub_class"].replace("plc", "toaster")
    with pytest.raises(ValueError, match="toaster"):
        TelemetryModel(ModelKind.RF).fit(table, labels, "x")

def test_input_must_be_a_table():
    model, table                = fitted(ModelKind.RF)
    with pytest.raises(TypeError):
        model.predict(table[list(FEATURES)].to_numpy())

@pytest.mark.parametrize("kind", KINDS)
def test_save_and_load_give_same_model(kind, tmp_path):
    model, table                = fitted(kind)
    path                        = model.save(tmp_path / f"{kind}.joblib")
    loaded                      = TelemetryModel.load(path)
    assert loaded.split_id == "test-split"
    assert loaded.classes == model.classes
    assert np.array_equal(
        loaded.predict_proba(table),
        model.predict_proba(table)
    )

def test_load_refuses_other_sklearn_version(tmp_path):
    model, _                    = fitted(ModelKind.RF)
    path                        = model.save(tmp_path / "rf.joblib")
    saved                       = joblib.load(path)
    saved["sklearn"]            = "0.0.1"
    joblib.dump(saved, path)
    with pytest.raises(RuntimeError, match="0.0.1"):
        TelemetryModel.load(path)
