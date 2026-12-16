"""
test_knobs.py
What:  Proves that a knob changes one number and nothing else, and that results keep their label.
Core:  every test
Shell: none; load_params reads the real params.yaml once
"""

from itertools import product

import pytest

from navigate.compare import TABLES, Job
from navigate.fakes import quick_params
from navigate.knobs import count_machines, run_knobs, turn_knob
from navigate.maps.generate import MapStyle
from navigate.params import load_params

PARAMS, QUICK = load_params(), quick_params()


def test_only_the_named_number_changes():
    """Purpose: "one change at a time" is the whole point of the study."""
    half = 0.5
    turned = turn_knob(PARAMS, {"tabular": {"discount": half}})
    assert turned.tabular.discount == half
    assert turn_knob(turned, {"tabular": {"discount": PARAMS.tabular.discount}}) == PARAMS


def test_misspelt_knob_is_refused():
    """Purpose: otherwise the study would compare a setting with itself."""
    with pytest.raises(TypeError, match="discuont"):
        turn_knob(PARAMS, {"tabular": {"discuont": 0.5}})


@pytest.mark.parametrize("knob", PARAMS.knobs)
def test_every_knob_in_the_file_can_be_turned(knob):
    """Purpose: a bad knob shows up now, not after an hour."""
    assert (turn_knob(PARAMS, PARAMS.knobs[knob]) == PARAMS) == (not PARAMS.knobs[knob])


def test_results_stay_next_to_their_knob():
    """Purpose: the trainings finish in any order, and a mix-up would look like a finding."""
    rows = run_knobs(QUICK)
    cases = list(product(QUICK.knobs.items(), TABLES))
    assert len(rows) == len(cases)
    for row, ((knob, changes), planner) in zip(rows, cases, strict=True):
        params = turn_knob(QUICK, changes)
        jobs = [
            Job(planner, MapStyle.CORRIDORS, 10, 0, seed)
            for seed in range(params.compare.table_repeats)
        ]
        assert row == {
            "knob": knob,
            "planner": planner.value,
            "all_machines": len(params.maps.roster),
            "machines": [count_machines(job, params) for job in jobs],
        }
