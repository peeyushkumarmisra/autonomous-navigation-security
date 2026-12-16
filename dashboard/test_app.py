"""
test_app.py
What:  Proves that the viewer opens, with and without results.
Core:  every test
Shell: none
"""

import pytest

import run_navigate
from core import config
from navigate.compare import Planner, save_outcomes
from navigate.fakes import fake_knobs, fake_outcome
from navigate.params import load_params

testing = pytest.importorskip("streamlit.testing.v1", reason="streamlit isn't installed yet")
WAIT_S = 60
SIZES = (10, 20)


@pytest.fixture
def page(monkeypatch, tmp_path):
    """Purpose: the viewer, pointed at an empty results folder."""
    for name in ("TRIPS_FILE", "KNOBS_FILE", "REPORT_FILE"):
        monkeypatch.setattr(run_navigate, name, tmp_path / name)
    monkeypatch.setattr(run_navigate, "PLOTS_DIR", tmp_path)
    monkeypatch.setattr(config, "PLOTS_DIR", tmp_path)
    script = config.PROJECT_ROOT / "dashboard" / "app.py"
    return testing.AppTest.from_file(str(script), default_timeout=WAIT_S)


def test_viewer_says_what_to_do_without_results(page):
    """Purpose: a new user should read a hint, not an error."""
    page.run()
    assert not page.exception
    hints = [box.value for box in page.info]
    assert any("run_navigate.py" in hint for hint in hints)
    assert any("run_inspect.py" in hint for hint in hints)


def test_viewer_shows_the_saved_results(page):
    """Purpose: everything the run script writes appears, and choosing another map works."""
    params = load_params()
    outcomes = [fake_outcome(planner, size=size) for planner in Planner for size in SIZES]
    save_outcomes(outcomes, run_navigate.TRIPS_FILE)
    run_navigate.save_knobs(fake_knobs({knob: [10, 8] for knob in params.knobs}))
    run_navigate.report(params, tuple(Planner))
    page.run()
    assert not page.exception
    assert [tab.label for tab in page.tabs] == ["Planners", "Routes", "Report", "Machine checks"]
    assert not any("run_navigate.py" in box.value for box in page.info)
    assert "which planner breaks first" in page.markdown[0].value
    page.selectbox[1].select(SIZES[1]).run()
    assert not page.exception
