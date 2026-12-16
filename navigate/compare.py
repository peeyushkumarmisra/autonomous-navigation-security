"""
compare.py
What:  Trains every planner on every map and grades it three times: on the map it knows, with one
       cell of its route blocked, and on maps it has never seen.
Core:  settled_after, list_jobs, prepare, run_job
Shell: run_all, save_outcomes, load_outcomes
"""

import json
import logging
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from enum import StrEnum
from itertools import product
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import torch

from navigate.maps.generate import MapStyle, generate_map
from navigate.params import Params
from navigate.planners.deep import net_chooser, train_net
from navigate.planners.tabular import Rule, table_chooser, train_table
from navigate.route import best_order, nearest_first
from navigate.stress import block_one_cell
from navigate.trip import Trip, take_trip
from navigate.world import World

log = logging.getLogger(__name__)


# TYPED
class Planner(StrEnum):
    """The six planners, simplest family first."""

    BEST_ORDER = "best_order"
    NEAREST_FIRST = "nearest_first"
    TABLE_Q = "table_q_learning"
    TABLE_SARSA = "table_sarsa"
    DEEP_Q = "deep_q_learning"
    DEEP_SARSA = "deep_sarsa"


# TYPED
class Trial(StrEnum):
    """Where a planner is graded."""

    HOME = "home"
    BLOCKED = "blocked"
    UNSEEN = "unseen"


SEARCH = {Planner.BEST_ORDER: best_order, Planner.NEAREST_FIRST: nearest_first}
TABLES = {Planner.TABLE_Q: Rule.Q_LEARNING, Planner.TABLE_SARSA: Rule.SARSA}
NETS = {Planner.DEEP_Q: Rule.Q_LEARNING, Planner.DEEP_SARSA: Rule.SARSA}


# TYPED
@dataclass(frozen=True)
class Job:
    """One training: which planner, on which map, with which random choices."""

    planner: Planner
    style: MapStyle
    size: int
    map_seed: int
    learner_seed: int


# TYPED
@dataclass(frozen=True)
class Grade:
    """One graded trip. best_* belong to the best possible trip on the same map."""

    trial: Trial
    tested_on: int
    reward: float
    best_reward: float
    machines: int
    all_machines: int
    moves: int
    best_moves: int
    bumps: int
    ending: str
    route: tuple[tuple[int, int], ...]

    @property
    def score(self) -> float:
        """
        Purpose:    Puts every map on one scale, whatever its size.
        Input:      none.
        Output:     float 0 to 1, reward as a share of the best possible reward.
        Complexity: O(1) time, O(1) memory.
        Hazards:    A robot that bumps into a wall until the time is up reaches about -500%. The
                    floor at 0 stops one such trip from hiding all the others in an average.
        """
        return max(0.0, self.reward / self.best_reward)


# TYPED
@dataclass(frozen=True)
class Outcome:
    """Everything one Job produced. curve is the average score per block of episodes."""

    job: Job
    grades: tuple[Grade, ...]
    train_seconds: float
    practice_moves: int
    episodes: int
    settled: int | None
    curve: tuple[float, ...]


# TYPED
@dataclass(frozen=True)
class Skill:
    """A planner that is ready to use: plan makes a Trip on any map of the same size."""

    plan: Callable[[World], Trip]
    scores: list[float]
    moves: int


def settled_after(curve: np.ndarray, band: float) -> int | None:
    """
    Purpose:    Says when a learner stopped getting better.
    Input:      curve (n,) float64, average score per block.
                band, float, allowed distance from the last block, as a share of it.
    Output:     int, the first block after which it never leaves the band; None without a curve.
    Complexity: O(n) time, O(n) memory.
    Hazards:    A learner can settle on a bad plan. Read it next to the score.
    """
    if not len(curve):
        return None
    outside = np.abs(curve - curve[-1]) > band * abs(curve[-1])
    return int(np.flatnonzero(outside).max()) + 1 if outside.any() else 0


def list_jobs(params: Params, planners: tuple[Planner, ...] = tuple(Planner)) -> list[Job]:
    """
    Purpose:    The full plan of the comparison, slowest trainings first so the workers stay busy.
    Input:      params, Params.
                planners, the ones to run.
    Output:     list of Jobs.
    Complexity: O(jobs) time, O(jobs) memory.
    Hazards:    none.
    """
    jobs = []
    for planner, style, size in product(planners, params.maps.styles, params.maps.sizes):
        map_seeds = params.compare.deep_map_seeds if planner in NETS else params.maps.seeds
        repeats = params.compare.table_repeats if planner in TABLES else 1
        jobs += [Job(planner, style, size, *seeds) for seeds in product(map_seeds, range(repeats))]
    return sorted(jobs, key=lambda job: (job.planner not in NETS, -job.size))


def make_world(job: Job, map_seed: int, params: Params) -> World:
    """
    Purpose:    The map of a job, or another one of the same style and size.
    Input:      job, Job.
                map_seed, int.
                params, Params.
    Output:     World.
    Complexity: as generate_map.
    Hazards:    none.
    """
    maps = params.maps
    grid = generate_map(job.style, job.size, map_seed, maps.open_fraction, maps.roster)
    return World(grid, params.world)


def prepare(job: Job, world: World, params: Params) -> Skill:
    """
    Purpose:    Trains a planner, or hands over a search planner, which needs no practice.
    Input:      job, Job.
                world, World to practise on.
                params, Params.
    Output:     Skill.
    Complexity: as train_table or train_net.
    Hazards:    Neural learners on size 20 take minutes.
    """
    seed = job.learner_seed
    if job.planner in SEARCH:
        return Skill(SEARCH[job.planner], [], 0)
    if job.planner in TABLES:
        learned = train_table(world, TABLES[job.planner], params.tabular, seed)
        return Skill(
            lambda place: take_trip(place, table_chooser(learned.table, seed)),
            learned.scores,
            learned.moves,
        )
    trained = train_net(world, NETS[job.planner], params.deep, seed)
    return Skill(
        lambda place: take_trip(place, net_chooser(trained.net, place, params.deep.device)),
        trained.scores,
        trained.moves,
    )


def grade(trial: Trial, tested_on: int, trip: Trip, best: Trip) -> Grade:
    """
    Purpose:    Puts a trip next to the best possible one.
    Input:      trial, Trial.
                tested_on, int, the map's seed.
                trip, best, Trips on the same map.
    Output:     Grade.
    Complexity: O(moves) time, O(moves) memory.
    Hazards:    none.
    """
    return Grade(
        trial=trial,
        tested_on=tested_on,
        reward=trip.reward,
        best_reward=best.reward,
        machines=trip.machines,
        all_machines=best.machines,
        moves=trip.moves,
        best_moves=best.moves,
        bumps=trip.bumps,
        ending=trip.ending.name.lower(),
        route=tuple(tuple(cell) for cell in trip.cells),
    )


def run_job(job: Job, params: Params) -> Outcome:
    """
    Purpose:    One training and all its grades. Runs in its own process.
    Input:      job, Job.
                params, Params.
    Output:     Outcome.
    Complexity: as prepare, plus one trip per trial.
    Hazards:    Limits torch to one thread, so jobs side by side don't slow each other down. A
                planner that is stuck at the entry has no route to block; a cell of the best route
                is closed instead, or it would skip the trial and look better than it is.
    """
    torch.set_num_threads(1)
    home = make_world(job, job.map_seed, params)
    began = time.perf_counter()
    skill = prepare(job, home, params)
    seconds = time.perf_counter() - began

    trip, best = skill.plan(home), best_order(home)
    grades = [grade(Trial.HOME, job.map_seed, trip, best)]
    blocked = block_one_cell(home, trip, job.map_seed) or block_one_cell(home, best, job.map_seed)
    if blocked is not None:
        grades.append(grade(Trial.BLOCKED, job.map_seed, skill.plan(blocked), best_order(blocked)))
    for seed in params.compare.unseen_seeds:
        unseen = make_world(job, seed, params)
        grades.append(grade(Trial.UNSEEN, seed, skill.plan(unseen), best_order(unseen)))

    window = params.compare.settle_window
    blocks = len(skill.scores) // window
    curve = np.array(skill.scores[: blocks * window]).reshape(blocks, window).mean(axis=1)
    settled = settled_after(curve, params.compare.settle_band)
    return Outcome(
        job=job,
        grades=tuple(grades),
        train_seconds=seconds,
        practice_moves=skill.moves,
        episodes=len(skill.scores),
        settled=None if settled is None else settled * window,
        curve=tuple(curve.tolist()),
    )


def run_all(jobs: list[Job], params: Params) -> list[Outcome]:
    """
    Purpose:    Runs all jobs, several at a time.
    Input:      jobs, list of Jobs.
                params, Params.
    Output:     list of Outcomes, same order as jobs.
    Complexity: the sum of all jobs, divided by the workers.
    Hazards:    Each worker needs about 0.5 GB of memory. Results don't depend on the workers.
    """
    with get_context("spawn").Pool(params.compare.workers) as pool:
        waiting = [pool.apply_async(run_job, (job, params)) for job in jobs]
        outcomes = []
        for number, (job, result) in enumerate(zip(jobs, waiting, strict=True), start=1):
            outcomes.append(result.get())
            log.info(
                "%d/%d %s on %s_%d_s%d: %.0f s",
                number,
                len(jobs),
                job.planner,
                job.style,
                job.size,
                job.map_seed,
                outcomes[-1].train_seconds,
            )
    return outcomes


def save_outcomes(outcomes: list[Outcome], path: Path) -> None:
    """
    Purpose:    Keeps every trip, so charts and the viewer never need a new training.
    Input:      outcomes, list of Outcomes.
                path, Path of the JSON file.
    Output:     None. Writes the file.
    Complexity: O(trips * moves) time and memory.
    Hazards:    Overwrites the old file. OSError when the disk refuses.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps([asdict(outcome) for outcome in outcomes]), encoding="utf-8")


def load_outcomes(path: Path) -> list[Outcome]:
    """
    Purpose:    Reads the results back with the same types.
    Input:      path, Path of the JSON file.
    Output:     list of Outcomes.
    Complexity: O(file) time, O(file) memory.
    Hazards:    FileNotFoundError before the first run. TypeError when an older version wrote it.
    """
    outcomes = []
    for raw in json.loads(path.read_text(encoding="utf-8")):
        job = raw["job"]
        raw["job"] = Job(
            Planner(job["planner"]),
            MapStyle(job["style"]),
            job["size"],
            job["map_seed"],
            job["learner_seed"],
        )
        raw["grades"] = tuple(
            Grade(
                **{
                    **item,
                    "trial": Trial(item["trial"]),
                    "route": tuple(tuple(cell) for cell in item["route"]),
                }
            )
            for item in raw["grades"]
        )
        raw["curve"] = tuple(raw["curve"])
        outcomes.append(Outcome(**raw))
    return outcomes
