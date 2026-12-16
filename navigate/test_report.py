"""
test_report.py
What:  Proves the numbers in the report with results small enough to check by hand.
Core:  every test
Shell: none
"""

import numpy as np
import pandas as pd
import pytest

from navigate.compare import Planner, Trial
from navigate.fakes import fake_knobs, fake_outcome, quick_params
from navigate.report import (
    NAMES,
    TRIALS,
    effort,
    exit_shares,
    first_break,
    full_visits,
    in_order,
    markdown,
    mean_scores,
    on_shared_maps,
    settling,
    to_table,
    write_report,
)

LIMIT = 0.8


@pytest.fixture
def outcomes():
    """Purpose: best_order keeps up on both sizes, Q-learning fails on the larger one."""
    return [
        fake_outcome(Planner.TABLE_Q, size=10, reward=900),
        fake_outcome(Planner.TABLE_Q, size=10, reward=800, machines=9),
        fake_outcome(Planner.TABLE_Q, size=15, reward=-100, ending="time_up"),
        fake_outcome(Planner.BEST_ORDER, size=10, reward=1000, practice_moves=0),
        fake_outcome(Planner.BEST_ORDER, size=15, reward=1000, practice_moves=0),
    ]


def test_planners_are_compared_on_the_same_maps_only():
    """Purpose: the neural learners run on fewer maps; if those are the easy ones, they look better
    than they are."""
    table = [fake_outcome(Planner.TABLE_Q, map_seed=seed) for seed in (0, 1, 2)]
    neural = [fake_outcome(Planner.DEEP_Q, map_seed=seed) for seed in (0, 2)]
    assert on_shared_maps(table + neural) == [table[0], table[2], *neural]


def test_score_is_a_share_of_the_best_trip(outcomes):
    """Purpose: one scale for every map, and a lost trip counts as 0 instead of -500%."""
    scores = mean_scores(to_table(outcomes), Trial.HOME)
    assert list(scores.index) == [NAMES[Planner.BEST_ORDER], NAMES[Planner.TABLE_Q]]
    assert scores["corridors"].to_numpy() == pytest.approx(np.array([[1.0, 1.0], [0.85, 0.0]]))


def test_full_visit_needs_every_machine_and_the_exit(outcomes):
    """Purpose: ten machines without getting out is not a finished patrol."""
    table = to_table(outcomes)
    assert table[table["trial"] == "home"]["full"].tolist() == [True, False, False, True, True]
    row = full_visits(table).iloc[0]
    assert (row["trainings"], row["full visits"], row["machines"]) == (2, 1, 9.5)
    assert row["reward"] == (900 + 800) / 2


def test_first_break_names_the_smallest_failing_size(outcomes):
    """Purpose: this table answers the question of Project B."""
    assert first_break(to_table(outcomes), LIMIT)["corridors"].tolist() == ["never", "15x15"]


def test_exit_shares_count_trips_that_got_out(outcomes):
    """Purpose: the trials stand in the order known, blocked, unseen in every picture."""
    shares = exit_shares(to_table(outcomes))
    assert list(shares.columns) == [("corridors", trial.value) for trial in TRIALS]
    assert shares.to_numpy() == pytest.approx(np.array([[1, 1, 1], [2 / 3] * 3]))


def test_effort_tells_searching_from_learning(outcomes):
    """Purpose: a planner without practice must not look like a fast learner."""
    costs = effort(to_table(outcomes))
    assert costs[10].tolist() == ["no practice", "2.0 s (1.50 M moves)"]


def test_settling_is_about_learners_only(outcomes):
    """Purpose: a search planner has no episodes, so it has no place in this table."""
    episodes = settling(to_table(outcomes))
    assert list(episodes.index) == [NAMES[Planner.TABLE_Q]]
    assert episodes[("corridors", 10)].tolist() == ["2 of 4"]


def test_tables_are_written_for_github():
    """Purpose: one missing bar and GitHub shows raw text."""
    frame = pd.DataFrame([[1, "x"]], index=["row"], columns=[("rooms", 10), ("rooms", 15)])
    assert markdown(frame, "Planner") == (
        "| Planner | rooms 10 | rooms 15 |\n| --- | --- | --- |\n| row | 1 | x |"
    )


def test_planners_that_did_not_run_are_left_out():
    """Purpose: the report must work after --skip-deep."""
    frame = pd.DataFrame({"x": [1, 2]}, index=["table_sarsa", "best_order"])
    assert list(in_order(frame).index) == [NAMES[Planner.BEST_ORDER], NAMES[Planner.TABLE_SARSA]]


def test_report_has_no_holes(outcomes):
    """Purpose: a "nan" in the report means a case was lost on the way."""
    params = quick_params()
    knobs = fake_knobs({knob: [10, 9, 10] for knob in params.knobs})
    text = write_report(outcomes, knobs, params)
    assert "nan" not in text
    assert "| half the practice | 2 of 3 | 2 of 3 |" in text
    assert "| Q-learning, table | 85% | 0% |" in text
