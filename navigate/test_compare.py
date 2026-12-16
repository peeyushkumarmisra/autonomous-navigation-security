"""
test_compare.py
What:  Proves that every planner is trained and graded the same way, and that results survive a
       save. The trainings here are far too short to be good; only the bookkeeping is tested.
Core:  every test
Shell: none
"""

from dataclasses import replace

import numpy as np
import pytest

from navigate import compare
from navigate.compare import (
    NETS,
    SEARCH,
    TABLES,
    Job,
    Planner,
    Skill,
    Trial,
    list_jobs,
    load_outcomes,
    make_world,
    run_all,
    run_job,
    save_outcomes,
    settled_after,
)
from navigate.fakes import quick_params
from navigate.maps.generate import MapStyle
from navigate.params import load_params
from navigate.route import best_order
from navigate.trip import take_trip
from navigate.world import Action

QUICK = quick_params()


@pytest.mark.parametrize(
    ("curve", "settled"),
    [([], None), ([5, 5, 5], 0), ([0, 5, 10, 10], 2), ([10, 0, 10, 10.4], 2), ([-20, -10], 1)],
)
def test_settled_means_it_never_leaves_again(curve, settled):
    """Purpose: a learner that gets good and then worse has not settled."""
    assert settled_after(np.array(curve), band=0.05) == settled


def test_job_list_covers_every_case_once():
    """Purpose: a missing case would leave a hole in the report, a double one would bias it."""
    params = load_params()
    jobs = list_jobs(params)
    maps = len(params.maps.styles) * len(params.maps.sizes)
    seeds, neural_seeds = len(params.maps.seeds), len(params.compare.deep_map_seeds)
    per_map = len(SEARCH) + len(TABLES) * params.compare.table_repeats
    assert len(jobs) == len(set(jobs)) == maps * (seeds * per_map + neural_seeds * len(NETS))
    assert all(
        job.map_seed in params.compare.deep_map_seeds for job in jobs if job.planner in NETS
    )
    neural = [job.planner in NETS for job in jobs]
    assert neural == sorted(neural, reverse=True)


@pytest.mark.parametrize("planner", Planner)
def test_every_planner_takes_the_same_exam(planner):
    """Purpose: the comparison is only fair when all six are graded on the same maps."""
    job = Job(planner, MapStyle.ROOMS, 10, 0, 0)
    outcome = run_job(job, QUICK)
    exam = [(item.trial, item.tested_on) for item in outcome.grades]
    unseen = [(Trial.UNSEEN, seed) for seed in QUICK.compare.unseen_seeds]
    assert exam == [(Trial.HOME, 0), (Trial.BLOCKED, 0), *unseen]
    for item in outcome.grades:
        assert item.reward <= item.best_reward
        assert item.moves == len(item.route) - 1
    home = make_world(job, 0, QUICK)
    assert outcome.grades[0].best_reward == best_order(home).reward
    assert outcome.grades[0].route[0] == home.grid.entry
    assert bool(outcome.practice_moves) == bool(outcome.curve) == (planner not in SEARCH)


def test_stuck_planner_takes_the_whole_exam_on_the_right_maps(monkeypatch):
    """Purpose: a planner that never leaves the entry once skipped the blocked map, which made its
    average look better than it was."""
    given = []

    def plan(world):
        """Purpose: notes the map, then walks into the wall above the entry until time is up."""
        given.append(world.grid.free)
        return take_trip(world, lambda state: Action.UP)

    monkeypatch.setattr(compare, "prepare", lambda *_: Skill(plan, [], 0))
    job = Job(Planner.DEEP_Q, MapStyle.ROOMS, 10, 0, 0)
    outcome = run_job(job, QUICK)
    home, blocked, *unseen = given
    assert len(outcome.grades) == len(given)
    assert (home != blocked).sum() == 1
    for free, seed in zip(unseen, QUICK.compare.unseen_seeds, strict=True):
        assert (free == make_world(job, seed, QUICK).grid.free).all()


def test_workers_and_files_change_nothing(tmp_path):
    """Purpose: the same numbers must come out, however many trainings run side by side."""
    jobs = list_jobs(QUICK, (Planner.NEAREST_FIRST, Planner.TABLE_Q))
    save_outcomes(run_all(jobs, QUICK), tmp_path / "new" / "trips.json")
    loaded = load_outcomes(tmp_path / "new" / "trips.json")
    alone = [run_job(job, QUICK) for job in jobs]
    assert [replace(o, train_seconds=0) for o in loaded] == [
        replace(o, train_seconds=0) for o in alone
    ]
