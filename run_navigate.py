"""
run_navigate.py
What:  Project B in one command: builds the maps, trains and grades every planner, turns the knobs,
       and writes the report and the charts.
Core:  pick_routes
Shell: build_maps, compare, save_knobs, knobs, report, main
"""

import argparse
import json
import logging
import time

from core.config import PLOTS_DIR, RESULTS_DIR
from navigate import plots
from navigate.compare import (
    NETS,
    Grade,
    Outcome,
    Planner,
    Trial,
    list_jobs,
    load_outcomes,
    make_world,
    run_all,
    save_outcomes,
)
from navigate.knobs import run_knobs
from navigate.maps import build
from navigate.maps.generate import MapStyle
from navigate.maps.grid_map import GridMap
from navigate.params import Params, load_params
from navigate.report import NAMES, on_shared_maps, to_table, write_report

TRIPS_FILE = RESULTS_DIR / "b6_trips.json"
KNOBS_FILE = RESULTS_DIR / "b6_knobs.json"
REPORT_FILE = RESULTS_DIR / "b6_report.md"

log = logging.getLogger(__name__)


def pick_routes(outcomes: list[Outcome], params: Params) -> list[tuple[str, GridMap, Grade]]:
    """
    Purpose:    One trip per planner on the same corridor map, for the route picture.
    Input:      outcomes, list of Outcomes.
                params, Params; charts.size_shown and the first neural map seed choose the map.
    Output:     (name, GridMap, Grade) per planner that ran there.
    Complexity: O(outcomes) time, O(planners) memory.
    Hazards:    Shows the first training only. The report has the averages.
    """
    wanted = (MapStyle.CORRIDORS, params.charts.size_shown, params.compare.deep_map_seeds[0], 0)
    trips = []
    for planner in Planner:
        for outcome in outcomes:
            job = outcome.job
            if (job.planner, job.style, job.size, job.map_seed, job.learner_seed) == (
                planner,
                *wanted,
            ):
                grid = make_world(job, job.map_seed, params).grid
                home = next(item for item in outcome.grades if item.trial is Trial.HOME)
                trips.append((NAMES[planner], grid, home))
    return trips


def build_maps(params: Params, planners: tuple[Planner, ...]) -> None:
    """
    Purpose:    Step B1: the maps in MAPS/ that Project C will use.
    Input:      params, planners; not used.
    Output:     None. Writes MAPS/ and PLOTS/b1_maps.png.
    Complexity: seconds.
    Hazards:    none.
    """
    build.main()


def compare(params: Params, planners: tuple[Planner, ...]) -> None:
    """
    Purpose:    Steps B3 to B6: every planner on every map.
    Input:      params, Params.
                planners, the ones to run.
    Output:     None. Writes RESULTS/b6_trips.json.
    Complexity: minutes without the neural planners, up to an hour with them.
    Hazards:    Nothing is saved until every training is done.
    """
    save_outcomes(run_all(list_jobs(params, planners), params), TRIPS_FILE)


def save_knobs(rows: list[dict]) -> None:
    """
    Purpose:    Keeps the knob study, so the report never needs a new training.
    Input:      rows, from run_knobs.
    Output:     None. Writes RESULTS/b6_knobs.json.
    Complexity: O(rows) time, O(rows) memory.
    Hazards:    Overwrites the old file. OSError when the disk refuses.
    """
    KNOBS_FILE.write_text(json.dumps(rows), encoding="utf-8")


def knobs(params: Params, planners: tuple[Planner, ...]) -> None:
    """
    Purpose:    Step B6: one change at a time.
    Input:      params, Params.
                planners; not used, knobs only concern the table learners.
    Output:     None. Writes RESULTS/b6_knobs.json.
    Complexity: minutes.
    Hazards:    none.
    """
    save_knobs(run_knobs(params))


def report(params: Params, planners: tuple[Planner, ...]) -> None:
    """
    Purpose:    The written report and all charts, from the saved results.
    Input:      params, Params.
                planners; not used, the saved file decides.
    Output:     None. Writes RESULTS/b6_report.md and PLOTS/b*.png.
    Complexity: seconds.
    Hazards:    FileNotFoundError before compare and knobs have run.
    """
    outcomes = load_outcomes(TRIPS_FILE)
    turned = json.loads(KNOBS_FILE.read_text(encoding="utf-8"))
    shared, look = on_shared_maps(outcomes), params.charts
    table = to_table(shared)
    REPORT_FILE.write_text(write_report(outcomes, turned, params), encoding="utf-8")
    figures = {
        "b4_legacy_claim": plots.legacy_chart(to_table(outcomes), look),
        "b5_learning": plots.learning_chart(shared, look),
        "b6_scores": plots.score_chart(table, look),
        "b6_changes": plots.change_chart(table, look),
        "b6_knobs": plots.knob_chart(turned, look),
        "b6_routes": plots.route_chart(pick_routes(outcomes, params), look),
    }
    for name, figure in figures.items():
        figure.savefig(PLOTS_DIR / f"{name}.png", dpi=look.dpi)
    log.info("wrote %s and %d charts in %s", REPORT_FILE, len(figures), PLOTS_DIR)


STEPS = {"maps": build_maps, "compare": compare, "knobs": knobs, "report": report}


def main() -> None:
    """
    Purpose:    Runs the steps in order.
    Input:      none; reads the command line and params.yaml.
    Output:     None.
    Complexity: up to an hour; a few minutes with --skip-deep.
    Hazards:    --skip-deep overwrites earlier results with a run that has no neural planners.
    """
    parser = argparse.ArgumentParser(description="Project B, end to end")
    parser.add_argument("--from", dest="start", default="maps", choices=list(STEPS))
    parser.add_argument("--skip-deep", action="store_true", help="leave out the neural planners")
    choice = parser.parse_args()
    planners = tuple(p for p in Planner if not (choice.skip_deep and p in NETS))
    params = load_params()
    for folder in (RESULTS_DIR, PLOTS_DIR):
        folder.mkdir(parents=True, exist_ok=True)
    for name in list(STEPS)[list(STEPS).index(choice.start) :]:
        log.info("=== %s ===", name)
        began = time.perf_counter()
        STEPS[name](params, planners)
        log.info("--- %s done in %.0f s", name, time.perf_counter() - began)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
