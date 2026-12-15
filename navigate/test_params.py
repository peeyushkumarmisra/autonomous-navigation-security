"""
test_params.py
What:  Proves that a mistake in params.yaml stops the run instead of making a strange map.
Core:  every test
Shell: none; load_map_params reads the real params.yaml once
"""

import dataclasses

import pytest

from navigate.params import load_map_params, parse_map_params

PARAMS = load_map_params()


@pytest.mark.parametrize(
    "change",
    [
        {"open_fraction": 0},
        {"resolution_m": 0.3},
        {"free_thresh": 0.9},
        {"roster": PARAMS.roster + PARAMS.roster[:1]},
    ],
)
def test_bad_numbers_are_refused(change):
    """Purpose: a typo in params.yaml stops the run before any map is built."""
    with pytest.raises(ValueError):
        dataclasses.replace(PARAMS, **change)


def test_misspelt_key_is_refused():
    """Purpose: an unknown setting must not be ignored in silence."""
    raw = {"tunable": {"maps": {"styles": [], "sizes": [], "seeds": [], "roster": [], "sede": 1}}}
    with pytest.raises(TypeError, match="sede"):
        parse_map_params({**raw, "fixed": {"maps": {}}})
