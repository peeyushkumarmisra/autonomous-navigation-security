# =====================================================================
# inspection/grade.py: how detectors are graded (both channels)
# =====================================================================
# BIG PICTURE
#   A detector is only as good as its grade, and the grade is only
#   honest if it compares flags with the Trickster's log, item by
#   item. This file holds that comparison once, for telemetry (A4)
#   and camera images (A8), so both channels are judged the same way.
#
# WHAT IT DOES
#   summary()     detection rate on tampered items, false-alarm rate
#                 on clean items of the same run.
#   by_attack()   detection rate for each attack and strength.
#   by_episode()  per attack episode: caught at all? how many items
#                 after the attack began (time-to-detect)?
#
# WHAT IT DOES NOT DO
#   It never decides what is suspicious and never reads files. It
#   takes flags and the truth table and returns numbers.
#
# PROGRAMMING STYLES
#   Functional core: pure functions, tested on hand-made cases.
#   Design by contract: flags and truth must line up row for row.
# =====================================================================

import numpy as np
import pandas as pd

TRUTH_COLUMNS = ("round", "stream", "position", "attack", "strength",
                 "episode")


def _check(flags: np.ndarray, truth: pd.DataFrame) -> np.ndarray:
    flags = np.asarray(flags, dtype=bool)
    missing = [c for c in TRUTH_COLUMNS if c not in truth.columns]
    if missing:
        raise ValueError(f"truth table lacks {missing}")
    if len(flags) != len(truth):
        raise ValueError("one flag per item is required")
    return flags


def _rate(values: np.ndarray) -> float:
    return float(values.mean()) if len(values) else float("nan")


def summary(flags, truth: pd.DataFrame) -> dict:
    """Headline numbers for one detector on one run."""
    flags = _check(flags, truth)
    tampered = (truth["attack"] != "").to_numpy()
    return {
        "items": int(len(flags)),
        "tampered": int(tampered.sum()),
        "detection_rate": _rate(flags[tampered]),
        "false_alarm_rate": _rate(flags[~tampered]),
    }


def by_attack(flags, truth: pd.DataFrame) -> pd.DataFrame:
    """Detection rate per (attack, strength), tampered items only."""
    flags = _check(flags, truth)
    hit = truth.assign(flag=flags)[truth["attack"] != ""]
    table = hit.groupby(["attack", "strength"])["flag"].agg(
        items="size", detection_rate="mean",
    )
    return table.reset_index()


def by_episode(flags, truth: pd.DataFrame) -> pd.DataFrame:
    """One row per episode: caught, and delay in items if caught.

    Delay 0 means the very first tampered item was flagged.
    """
    flags = _check(flags, truth)
    hit = truth.assign(flag=flags)[truth["episode"] >= 0]
    rows = []
    for (round_, episode), group in hit.groupby(["round", "episode"]):
        group = group.sort_values("position")
        first = group["position"].iloc[0]
        flagged = group.loc[group["flag"], "position"]
        rows.append({
            "round": round_, "episode": episode,
            "attack": group["attack"].iloc[0],
            "strength": group["strength"].iloc[0],
            "length": len(group),
            "caught": not flagged.empty,
            "delay": (flagged.iloc[0] - first) if len(flagged)
            else np.nan,
        })
    return pd.DataFrame(rows, columns=[
        "round", "episode", "attack", "strength", "length", "caught",
        "delay",
    ])
