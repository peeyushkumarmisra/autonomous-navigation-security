"""
test_params.py
What:  Proves that a mistake in params.yaml stops the run instead of giving strange results.
Core:  every test
Shell: none; load_params reads the real params.yaml once
"""

import dataclasses

import pytest

from navigate.params import load_params, parse_map_params

PARAMS = load_params()


@pytest.mark.parametrize(
    ("section", "change"),
    [
        ("maps", {"open_fraction": 0}),
        ("maps", {"resolution_m": 0.3}),
        ("maps", {"free_thresh": 0.9}),
        ("maps", {"roster": PARAMS.maps.roster + PARAMS.maps.roster[:1]}),
        ("world", {"steps_per_cell": 0}),
        ("world", {"missed": -1}),
        ("world", {"exit_full": 50}),
        ("tabular", {"discount": 1.0}),
        ("tabular", {"learning_rate": 0}),
        ("tabular", {"explore_end": 1.1}),
        ("tabular", {"explore_decay": 1.5}),
        ("deep", {"players": 0}),
        ("deep", {"warm_up": 10}),
        ("deep", {"memory": 100_001}),
        ("deep", {"explore_share": 0}),
        ("deep", {"explore_end": 1.1}),
    ],
)
def test_bad_numbers_are_refused(section, change):
    """Purpose: a typo in params.yaml stops the run before any map or training starts."""
    with pytest.raises(ValueError):
        dataclasses.replace(getattr(PARAMS, section), **change)


@pytest.mark.parametrize("change", [{"unseen_seeds": (4, 100)}, {"deep_map_seeds": (0, 99)}])
def test_practice_maps_and_unseen_maps_stay_apart(change):
    """Purpose: a planner graded on a map it knows would look smarter than it is."""
    with pytest.raises(ValueError):
        dataclasses.replace(PARAMS, compare=dataclasses.replace(PARAMS.compare, **change))


@pytest.mark.parametrize("change", [{"sizes": (10, 15)}, {"styles": PARAMS.maps.styles[:1]}])
def test_route_picture_needs_a_map_that_was_run(change):
    """Purpose: the pictures come last, so a missing map would waste an hour of training."""
    with pytest.raises(ValueError, match="route picture"):
        dataclasses.replace(PARAMS, maps=dataclasses.replace(PARAMS.maps, **change))


def test_misspelt_key_is_refused():
    """Purpose: an unknown setting must not be ignored in silence."""
    raw = {"tunable": {"maps": {"styles": [], "sizes": [], "seeds": [], "roster": [], "sede": 1}}}
    with pytest.raises(TypeError, match="sede"):
        parse_map_params({**raw, "fixed": {"maps": {}}})
