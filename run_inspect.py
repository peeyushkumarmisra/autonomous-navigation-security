# =====================================================================
# run_inspect.py: Project A, end to end, in one command
# =====================================================================
# BIG PICTURE
#   Every Group A step has its own script. This one runs them in
#   order, so a fresh clone rebuilds every model, threshold, result
#   and chart of Project A with one command, the same every time.
#
# WHAT IT DOES
#   a1  telemetry models (RF, SVM)       inspection.telemetry.train
#   a2  reject option thresholds         ...telemetry.fit_reject
#   a4  telemetry IDS under attack       ...telemetry.run_attacks
#   a5  image features and encoder       ...vision.fit_features
#   a6  image detectors and DEC          ...vision.fit_detectors
#   a8  image IDS under attack           ...vision.run_attacks
#   plots  charts for A4 and A8          inspection.plots
#   verdict  demo of the A -> C contract inspection.verdict
#   "--from a6" starts at a6 and runs the rest, e.g. after the slow
#   encoder training in a5 is already done.
#
# WHAT IT DOES NOT DO
#   It holds no logic. A3 and A7 (the Tricksters) have no step of
#   their own here: a4 and a8 call them.
#
# PROGRAMMING STYLES
#   Imperative shell: the outermost shell of Group A.
# =====================================================================

import argparse
import time

from inspection import plots, verdict
from inspection.telemetry import fit_reject, run_attacks, train
from inspection.vision import fit_detectors, fit_features
from inspection.vision import run_attacks as vision_attacks

STEPS = {
    "a1": train.main,
    "a2": fit_reject.main,
    "a4": run_attacks.main,
    "a5": fit_features.main,
    "a6": fit_detectors.main,
    "a8": vision_attacks.main,
    "plots": plots.main,
    "verdict": verdict.main,
}


def main() -> None:
    parser = argparse.ArgumentParser(description="Project A, end to end")
    parser.add_argument("--from", dest="start", default="a1",
                        choices=list(STEPS))
    names = list(STEPS)
    start = names.index(parser.parse_args().start)
    for name in names[start:]:
        print(f"\n=== {name} ===")
        began = time.perf_counter()
        STEPS[name]()
        print(f"--- {name} done in "
              f"{time.perf_counter() - began:.0f} s")


if __name__ == "__main__":
    main()
