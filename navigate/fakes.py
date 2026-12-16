"""
fakes.py
What:  What the tests of Project B share: a map small enough to check by hand, settings small
       enough to train in seconds, and made-up results. Only tests import this file.
Core:  tiny_world, quick_params, fake_outcome, fake_knobs
Shell: none; load_params reads the real params.yaml
"""

from dataclasses import replace

import numpy as np

from navigate.compare import TABLES, Grade, Job, Outcome, Planner, Trial
from navigate.maps.generate import MapStyle
from navigate.maps.grid_map import Asset, Cell, GridMap, parse_unit
from navigate.params import Params, load_params
from navigate.world import World

TINY = ["#S##", "#.A#", "#A.#", "##E#"]
FAKE_BEST, FAKE_MACHINES = 1000.0, 10


def tiny_world(**change: float) -> World:
    """
    Purpose:    A 4x4 world that is easy to check by hand.
    Input:      change, scoring numbers to replace.
    Output:     World.
    Complexity: O(1) time, O(1) memory.
    Hazards:    none.
    """
    grid = GridMap(
        free=np.array([[char != "#" for char in row] for row in TINY]),
        entry=Cell(0, 1),
        exit=Cell(3, 2),
        assets=(Asset(parse_unit("CNC-M"), Cell(1, 2)), Asset(parse_unit("DRN-D"), Cell(2, 1))),
    )
    return World(grid, replace(load_params().world, **change))


def quick_params() -> Params:
    """
    Purpose:    The real settings, cut down to one small map and a few seconds of training.
    Input:      none.
    Output:     Params.
    Complexity: O(file) time, O(file) memory.
    Hazards:    A learner trained with these is useless.
    """
    params = load_params()
    return replace(
        params,
        maps=replace(params.maps, sizes=(10,), seeds=(0,)),
        tabular=replace(params.tabular, episodes=40),
        deep=replace(params.deep, moves_per_cell=100, hidden=(8,), warm_up=200),
        compare=replace(
            params.compare,
            table_repeats=2,
            deep_map_seeds=(0,),
            unseen_seeds=(100, 101),
            settle_window=2,
            workers=2,
        ),
        charts=replace(params.charts, size_shown=10),
        knobs={"as planned": {}, "half the practice": {"tabular": {"episodes": 20}}},
    )


def fake_outcome(
    planner: Planner,
    style: MapStyle = MapStyle.CORRIDORS,
    size: int = 10,
    map_seed: int = 0,
    reward: float = 500.0,
    machines: int = FAKE_MACHINES,
    ending: str = "exit",
    practice_moves: int = 1_500_000,
) -> Outcome:
    """
    Purpose:    An Outcome with exactly the numbers a test wants to see again.
    Input:      the fields to set; every trial gets the same trip.
    Output:     Outcome.
    Complexity: O(1) time, O(1) memory.
    Hazards:    The route fits tiny_world, whatever size says.
    """
    grades = tuple(
        Grade(
            trial=trial,
            tested_on=0,
            reward=reward,
            best_reward=FAKE_BEST,
            machines=machines,
            all_machines=FAKE_MACHINES,
            moves=3,
            best_moves=2,
            bumps=1,
            ending=ending,
            route=((0, 1), (1, 1), (1, 1), (1, 2)),
        )
        for trial in Trial
    )
    return Outcome(
        job=Job(planner, style, size, map_seed, 0),
        grades=grades,
        train_seconds=2.0,
        practice_moves=practice_moves,
        episodes=4,
        settled=2,
        curve=(100.0, reward),
    )


def fake_knobs(machines: dict[str, list[int]]) -> list[dict]:
    """
    Purpose:    Rows like those of run_knobs.
    Input:      machines, knob name to the machines of each training.
    Output:     list of dicts, two per knob.
    Complexity: O(knobs) time, O(knobs) memory.
    Hazards:    none.
    """
    return [
        {"knob": knob, "planner": planner.value, "all_machines": FAKE_MACHINES, "machines": counts}
        for knob, counts in machines.items()
        for planner in TABLES
    ]
