# =====================================================================
# test_run_inspect.py: the Project A runner
# =====================================================================
# BIG PICTURE
#   run_inspect.py must run the steps in the order they depend on
#   each other, and "--from" must restart at the right one. These
#   tests replace each step with a recorder, so nothing is trained.
#
# WHAT IT DOES
#   Checks the step order and that --from skips the earlier steps.
#
# WHAT IT DOES NOT DO
#   It runs no real step.
#
# PROGRAMMING STYLES
#   Imperative shell under test, with its work swapped for fakes.
# =====================================================================

import sys

import run_inspect


def test_steps_follow_their_dependencies():
    assert list(run_inspect.STEPS) == [
        "a1", "a2", "a4", "a5", "a6", "a8", "plots", "verdict",
    ]


def test_from_restarts_at_the_named_step(monkeypatch):
    ran = []
    fake = {name: (lambda n=name: ran.append(n))
            for name in run_inspect.STEPS}
    monkeypatch.setattr(run_inspect, "STEPS", fake)
    monkeypatch.setattr(sys, "argv", ["run_inspect.py", "--from", "a6"])
    run_inspect.main()
    assert ran == ["a6", "a8", "plots", "verdict"]
