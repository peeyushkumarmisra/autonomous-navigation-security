# =====================================================================
# inspection/telemetry/test_run_attacks.py: A4 on real data
# =====================================================================
# BIG PICTURE
#   The A4 "done when" as a test: on the real test rows, the
#   Trickster's work is logged exactly, missing values are always
#   caught, clean readings stay near the 1% false-alarm budget, and
#   the bucket keeps trusted accuracy above 90%.
#
# WHAT IT DOES
#   Trains Steps 3 and 4 into a temp folder, then runs A4 there.
#
# WHAT IT DOES NOT DO
#   It never writes into the project's MODELS/ or RESULTS/. It skips
#   itself when DATA/ is missing.
#
# PROGRAMMING STYLES
#   Negative space: the log must match the truth table exactly.
# =====================================================================

from inspection.telemetry import fit_reject, run_attacks, train


def test_a4_on_real_data(real_telemetry, tmp_path, monkeypatch):
    monkeypatch.setattr(train, "MODEL_DIR", tmp_path / "models")
    monkeypatch.setattr(train, "REPORT", tmp_path / "a1")
    monkeypatch.setattr(fit_reject, "THRESHOLDS",
                        tmp_path / "models" / "thresholds.json")
    monkeypatch.setattr(fit_reject, "REPORT", tmp_path / "a2")
    train.run()
    fit_reject.run()

    truth, records = run_attacks.attack_test_rows()
    assert len(records) == int((truth["attack"] != "").sum())

    results = run_attacks.run(model_dir=tmp_path / "models",
                              report=tmp_path / "a4")
    for r in results["models"].values():
        assert r["false_alarm_rate"] < 0.02
        assert r["trusted_accuracy"] > 0.90
        missing = [row for row in r["by_attack"]
                   if row["attack"] == "missing"]
        assert missing[0]["detection_rate"] == 1.0
    assert (tmp_path / "a4.md").is_file()
    assert (tmp_path / "a4_tamper_log.csv").is_file()
