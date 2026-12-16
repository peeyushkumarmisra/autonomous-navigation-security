"""
knobs.py
What:  Changes one number at a time and trains the table learners again, to see which number makes
       them skip machines.
Core:  turn_knob, count_machines
Shell: run_knobs
"""

from dataclasses import replace
from itertools import product
from multiprocessing import get_context

from navigate.compare import TABLES, Job, make_world, prepare
from navigate.maps.generate import MapStyle
from navigate.params import Params


def turn_knob(params: Params, changes: dict[str, dict[str, float]]) -> Params:
    """
    Purpose:    The same settings with a few numbers replaced.
    Input:      params, Params.
                changes, section name to the numbers to replace.
    Output:     new Params.
    Complexity: O(changes) time, O(1) memory.
    Hazards:    TypeError on a misspelt name. ValueError when the new number breaks a rule.
    """
    sections = {name: replace(getattr(params, name), **values) for name, values in changes.items()}
    return replace(params, **sections)


def count_machines(job: Job, params: Params) -> int:
    """
    Purpose:    One training, judged by the machines it ends up visiting.
    Input:      job, Job with a table planner.
                params, Params with the knob already turned.
    Output:     int, machines on the final trip.
    Complexity: as train_table.
    Hazards:    none.
    """
    world = make_world(job, job.map_seed, params)
    return prepare(job, world, params).plan(world).machines


def run_knobs(params: Params) -> list[dict]:
    """
    Purpose:    Every knob, both table learners, on all 10x10 corridor maps.
    Input:      params, Params.
    Output:     one dict per knob and planner: knob, planner, all_machines, and machines, which
                has one number per training.
    Complexity: knobs * 2 * maps * repeats trainings.
    Hazards:    none.
    """
    seeds = list(product(params.maps.seeds, range(params.compare.table_repeats)))
    rows, tasks = [], []
    for (knob, changes), planner in product(params.knobs.items(), TABLES):
        turned = turn_knob(params, changes)
        rows.append(
            {"knob": knob, "planner": planner.value, "all_machines": len(params.maps.roster)}
        )
        tasks += [
            (Job(planner, MapStyle.CORRIDORS, min(params.maps.sizes), *pair), turned)
            for pair in seeds
        ]
    with get_context("spawn").Pool(params.compare.workers) as pool:
        counts = pool.starmap(count_machines, tasks)
    for number, row in enumerate(rows):
        row["machines"] = counts[number * len(seeds) : (number + 1) * len(seeds)]
    return rows
