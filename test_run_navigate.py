"""
test_run_navigate.py
What:  Proves that the steps run in the right order, and that the last step writes everything.
Core:  every test
Shell: none
"""

import sys

import pytest

import run_navigate
from navigate.compare import NETS, Planner, list_jobs, run_job, save_outcomes
from navigate.fakes import fake_knobs, quick_params


@pytest.fixture
def recorded(monkeypatch, tmp_path):
    """Purpose: replaces every step by a note, so nothing is trained."""
    ran = []
    steps = {
        name: lambda params, planners, name=name: ran.append((name, planners))
        for name in run_navigate.STEPS
    }
    monkeypatch.setattr(run_navigate, "STEPS", steps)
    monkeypatch.setattr(run_navigate, "RESULTS_DIR", tmp_path / "results")
    monkeypatch.setattr(run_navigate, "PLOTS_DIR", tmp_path / "plots")
    return ran


@pytest.mark.parametrize(
    ("words", "steps"),
    [
        ([], ["maps", "compare", "knobs", "report"]),
        (["--from", "knobs"], ["knobs", "report"]),
        (["--from", "report"], ["report"]),
    ],
)
def test_steps_run_in_order(monkeypatch, recorded, words, steps):
    """Purpose: the report needs the trips, and the trips need the maps."""
    monkeypatch.setattr(sys, "argv", ["run_navigate.py", *words])
    run_navigate.main()
    assert [name for name, _ in recorded] == steps
    assert all(planners == tuple(Planner) for _, planners in recorded)


def test_skip_deep_leaves_out_the_slow_planners(monkeypatch, recorded):
    """Purpose: a quick look must take minutes, not an hour."""
    monkeypatch.setattr(sys, "argv", ["run_navigate.py", "--skip-deep"])
    run_navigate.main()
    assert all(not set(planners) & set(NETS) for _, planners in recorded)


def test_report_step_writes_the_report_and_every_chart(monkeypatch, tmp_path):
    """Purpose: from saved results to finished pictures, with nothing in between left out."""
    for name in ("TRIPS_FILE", "KNOBS_FILE", "REPORT_FILE"):
        monkeypatch.setattr(run_navigate, name, tmp_path / name)
    monkeypatch.setattr(run_navigate, "PLOTS_DIR", tmp_path)
    params = quick_params()
    outcomes = [run_job(job, params) for job in list_jobs(params)]
    save_outcomes(outcomes, tmp_path / "TRIPS_FILE")
    rows = fake_knobs({knob: [10, 8] for knob in params.knobs})
    run_navigate.save_knobs(rows)
    run_navigate.report(params, tuple(Planner))
    assert "which planner breaks first" in (tmp_path / "REPORT_FILE").read_text(encoding="utf-8")
    assert {path.stem for path in tmp_path.glob("*.png")} == {
        "b4_legacy_claim",
        "b5_learning",
        "b6_scores",
        "b6_changes",
        "b6_knobs",
        "b6_routes",
    }
    assert len(run_navigate.pick_routes(outcomes, params)) == len(Planner)
