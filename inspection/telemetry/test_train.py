# =====================================================================
# inspection/telemetry/test_train.py: tests for the A1 training shell
# =====================================================================
# BIG PICTURE
#   The A1 baseline goes into the README and into interviews, so its
#   grading must be right. These tests check the grading maths on
#   cases with known answers, then run the whole A1 pipeline on the
#   real data into a temp folder.
#
# WHAT IT DOES
#   - evaluate(): perfect and half-wrong predictions give the
#     expected balanced accuracy, recall and confusion matrix.
#   - to_markdown(): the report names both models and the legacy
#     caveat.
#   - run() on real data: writes both models and both reports, and
#     the models were fitted on the split they claim.
#
# WHAT IT DOES NOT DO
#   It never writes into the project's MODELS/ or RESULTS/: run() is
#   pointed at pytest's temp folder.
#
# PROGRAMMING STYLES
#   Functional core: the pure functions are tested with hand-made
#     inputs whose right answer is known in advance.
# =====================================================================

import json

import pytest

from core import splits
from inspection.telemetry import train
from inspection.telemetry.models import ModelKind, TelemetryModel

CLASSES = ("a", "b")


def test_perfect_predictions_score_one():
    result = train.evaluate(["a", "b", "b"], ["a", "b", "b"], CLASSES)
    assert result["balanced_accuracy"] == 1.0
    assert result["confusion"] == [[1, 0], [0, 2]]


def test_balanced_accuracy_weights_classes_equally():
    # "a": 1 of 1 right. "b": 1 of 3 right. Plain accuracy is 2/4,
    # balanced accuracy is the mean of 1 and 1/3.
    truth = ["a", "b", "b", "b"]
    guess = ["a", "b", "a", "a"]
    result = train.evaluate(truth, guess, CLASSES)
    assert result["accuracy"] == 0.5
    assert result["balanced_accuracy"] == pytest.approx(2 / 3)
    assert result["per_class"]["b"]["recall"] == pytest.approx(1 / 3)
    assert result["per_class"]["b"]["support"] == 3


def test_markdown_names_models_and_caveat():
    grades = train.evaluate(["a", "b"], ["a", "b"], CLASSES)
    results = {
        "split_id": "abc", "seed": 1, "features": ["x"],
        "legacy_note": train.LEGACY_NOTE,
        "models": {"rf": {"val": grades, "test": grades,
                          "fit_seconds": 1.0}},
    }
    text = train.to_markdown(results)
    assert "| rf | 1.0000 | 1.0000" in text
    assert "Not a fair comparison" in text


def test_run_on_real_data(real_telemetry, tmp_path, monkeypatch):
    monkeypatch.setattr(train, "MODEL_DIR", tmp_path / "models")
    monkeypatch.setattr(train, "REPORT", tmp_path / "a1")
    results = train.run()
    split = splits.split_telemetry(real_telemetry.table)
    assert results["split_id"] == splits.fingerprint(split)
    assert results["rows"]["train"] == len(split.train)
    for kind in ModelKind:
        model = TelemetryModel.load(train.model_path(kind))
        assert model.split_id == results["split_id"]
        grades = results["models"][kind.value]["test"]
        assert grades["balanced_accuracy"] > 0.99
    saved = json.loads((tmp_path / "a1.json").read_text())
    assert set(saved["models"]) == {"rf", "svm"}
    assert (tmp_path / "a1.md").is_file()
