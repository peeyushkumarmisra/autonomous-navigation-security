#!/usr/bin/env python3
"""
grade_visits.py
What:  Measures how good the visits are before the robot drives: how often an honest machine is
       accused, and how often each fake is caught. Run: ros2 run patrol_showcase grade_visits.py
Core:  to_markdown
Shell: grade, main
"""

import logging

import numpy as np
import pandas as pd

from core.config import RESULTS_DIR
from inspection.verdict import Inspector
from navigate.params import load_map_params
from patrol_showcase.settings import read_section
from patrol_showcase.startup import load_inspector, read_images
from patrol_showcase.visit import ATTACKS, CLEAN, Archive, VisitSettings, judge, tamper

REPORT_FILE = RESULTS_DIR / "c4_visits.md"

log = logging.getLogger(__name__)


def grade(archive: Archive, part: str, rounds: int, inspector: Inspector) -> pd.DataFrame:
    """
    Purpose:    Visits every machine of the maps many times, honest and faked in every way.
    Input:      archive, Archive.
                part, "val" or "test", the part that archive holds.
                rounds, int, visits per machine and attack.
                inspector, Inspector of Part A.
    Output:     DataFrame, one row per visit: attack, is_new, part_a and vote (True = suspicious).
    Complexity: O(machines * attacks * rounds) visits, about 50 ms each.
    Hazards:    none.
    """
    settings = archive.settings
    rng, rows = np.random.default_rng(settings.seed), []
    for unit in load_map_params().roster:
        is_new = str(unit) in archive.new_units
        if part == "val" and is_new:
            continue
        for attack in (CLEAN, *ATTACKS):
            for _ in range(rounds):
                visit = archive.visit(unit, rng)
                if attack != CLEAN:
                    visit = tamper(visit, attack, archive, rng)
                verdict = inspector.inspect(
                    str(unit), unit.asset_class.value, visit.readings, visit.frames
                )
                trusted, _ = judge(verdict, is_new, settings)
                rows.append(
                    {
                        "attack": attack,
                        "is_new": is_new,
                        "part_a": bool(verdict.reasons),
                        "vote": not trusted,
                    }
                )
    return pd.DataFrame(rows)


def to_markdown(val: pd.DataFrame, test: pd.DataFrame) -> str:
    """
    Purpose:    The result as a table for the README and the step log.
    Input:      val, test, from grade.
    Output:     str, Markdown.
    Complexity: O(rows) time, O(rows) memory.
    Hazards:    New machines are left out; they are never trusted.
    """
    lines = [
        "# C4: can the robot trust a machine after one visit?",
        "",
        "| Visits | Part A alone calls it suspicious | With the vote |",
        "|---|---|---|",
    ]
    groups = [("honest, validation data", val[val["attack"] == CLEAN])]
    known = test[~test["is_new"]]
    groups += [
        (
            "honest, test data" if name == CLEAN else f"faked: {name}",
            known[known["attack"] == name],
        )
        for name in (CLEAN, *ATTACKS)
    ]
    lines += [
        f"| {name} | {g['part_a'].mean():.0%} | {g['vote'].mean():.0%} |" for name, g in groups
    ]
    return "\n".join(lines) + "\n"


def main() -> None:
    """
    Purpose:    Writes RESULTS/c4_visits.md.
    Input:      none; reads params.yaml, the dataset and MODELS/.
    Output:     None.
    Complexity: minutes.
    Hazards:    FileNotFoundError when run_inspect.py hasn't saved the models yet.
    """
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    section = read_section("inspector")
    rounds = section.pop("grade_rounds")
    settings, records = VisitSettings(**section), read_images()
    inspector = load_inspector(records)
    tables = [
        grade(Archive(part, settings, records), part, rounds, inspector)
        for part in ("val", "test")
    ]
    REPORT_FILE.write_text(to_markdown(*tables), encoding="utf-8")
    log.info("%s\nsaved %s", REPORT_FILE.read_text(encoding="utf-8"), REPORT_FILE)


if __name__ == "__main__":
    main()
