# =====================================================================
# inspection/telemetry/test_fit_reject.py: tests for the A2 shell
# =====================================================================
# BIG PICTURE
#   The Step 4 "done when" in test form: on the real data, about 1%
#   of clean test rows land in the bucket. Also proves the guard that
#   stops thresholds from being set with a model from another split.
#
# WHAT IT DOES
#   Trains both models into a temp folder (Step 3), sets the
#   thresholds (Step 4), checks the clean test bucket rate, then
#   asks for a different seed and expects SplitMismatchError.
#
# WHAT IT DOES NOT DO
#   It never touches the project's MODELS/ or RESULTS/. It skips
#   itself when DATA/ is missing.
#
# PROGRAMMING STYLES
#   Negative space: the mismatch test proves a threshold can never
#     be fitted on rows the model may have trained on.
# =====================================================================

import json

import pytest

from inspection.telemetry import fit_reject, train


@pytest.fixture
def temp_outputs(tmp_path, monkeypatch):
    """Point every file Steps 3 and 4 write at a temp folder."""
    monkeypatch.setattr(train, "MODEL_DIR", tmp_path / "models")
    monkeypatch.setattr(train, "REPORT", tmp_path / "a1")
    monkeypatch.setattr(fit_reject, "THRESHOLDS",
                        tmp_path / "models" / "thresholds.json")
    monkeypatch.setattr(fit_reject, "REPORT", tmp_path / "a2")
    return tmp_path


def test_about_one_percent_of_clean_test_rows(real_telemetry,
                                              temp_outputs):
    trained = train.run()
    results = fit_reject.run()
    assert results["split_id"] == trained["split_id"]
    for r in results["models"].values():
        assert r["val"]["suspicious_rate"] <= 0.01
        # "About 1%": a few rows either side of 14.7 of 1,472.
        assert 0.003 <= r["test"]["suspicious_rate"] <= 0.02
        assert r["test"]["trusted_accuracy"] >= 0.99
    saved = json.loads(
        (temp_outputs / "models" / "thresholds.json").read_text()
    )
    assert set(saved["thresholds"]) == {"rf", "svm"}

    with pytest.raises(fit_reject.SplitMismatchError):
        fit_reject.run(seed=7)
