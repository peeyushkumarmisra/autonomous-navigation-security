"""
test_plots.py
What:  Proves that the charts show the numbers they were given, and that no panel stays empty.
Core:  every test
Shell: none
"""

import numpy as np
import pytest

from navigate import plots
from navigate.compare import Planner
from navigate.fakes import fake_knobs, fake_outcome, tiny_world
from navigate.maps.generate import MapStyle
from navigate.params import load_params
from navigate.report import to_table

LOOK = load_params().charts


@pytest.fixture
def outcomes():
    """Purpose: two styles, two table learners, and a score that is easy to find in a picture."""
    return [
        fake_outcome(planner, style=style, reward=reward, machines=machines)
        for style in MapStyle
        for planner, reward, machines in [
            (Planner.TABLE_Q, 900.0, 10),
            (Planner.TABLE_SARSA, -2.0, 8),
        ]
    ]


def test_tables_print_their_numbers(outcomes):
    """Purpose: the colour gives the idea, the number is the result."""
    table = to_table(outcomes)
    for axis in plots.score_chart(table, LOOK).axes:
        assert [text.get_text() for text in axis.texts] == ["90%", "0%"]
        colours = axis.collections[0].get_array().flatten()
        rows = [int(text.get_position()[1]) for text in axis.texts]
        assert colours[rows].tolist() == pytest.approx([0.9, 0.0])
    for axis in plots.change_chart(table, LOOK).axes:
        assert [text.get_text() for text in axis.texts] == ["100%"] * 6


def test_learning_chart_has_one_line_per_learner(outcomes):
    """Purpose: a learner that is missing here would look as if it never ran."""
    figure = plots.learning_chart(outcomes, LOOK)
    for axis in figure.axes:
        ends = [line.get_ydata()[-1] for line in axis.lines]
        assert ends == pytest.approx([0.9, -0.002])


def test_legacy_chart_counts_trainings(outcomes):
    """Purpose: the bars answer "how often did it visit all machines?"."""
    for axis in plots.legacy_chart(to_table(outcomes), LOOK).axes:
        heights = [bar.get_height() for bar in axis.patches]
        assert heights == [0, 0, 1, 1, 0, 0]


def test_knob_chart_shows_full_visits_only():
    """Purpose: nine of ten machines isn't a full visit, even when nobody did better."""
    axis = plots.knob_chart(fake_knobs({"a": [9, 9], "b": [10, 9]}), LOOK).axes[0]
    for line in axis.lines:
        np.testing.assert_allclose(line.get_xdata(), [0, 0.5])


def test_every_trip_gets_its_own_map(outcomes):
    """Purpose: this chart was once saved with six empty panels."""
    grid = tiny_world().grid
    trips = [(f"trip {i}", grid, outcomes[0].grades[0]) for i in range(4)]
    figure = plots.route_chart(trips, LOOK)
    drawn = [axis for axis in figure.axes if axis.axison]
    assert len(drawn) == len(trips)
    for axis, (name, _, grade) in zip(drawn, trips, strict=True):
        assert axis.get_title(loc="left") == f"{name}, 90%\n10 of 10 machines, 3 moves"
        assert len(axis.lines[0].get_xdata()) == len(grade.route)
