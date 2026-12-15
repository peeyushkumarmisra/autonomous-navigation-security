# =====================================================================
# inspection/plots.py: the Project A charts (A8)
# =====================================================================
# BIG PICTURE
#   The tables in RESULTS/ hold every number; these charts show the
#   three answers at a glance for the README and LinkedIn:
#     1. Telemetry: how detection grows with attack strength, RF vs
#        SVM (A4).
#     2. Images: detection vs patch size, noise and occlusion, per
#        detector (A8). This is the smallest-patch answer.
#     3. False alarms: clean test frames vs honest new units.
#
# WHAT IT DOES
#   Reads RESULTS/a4_telemetry_ids.json and a8_vision_ids.json and
#   saves PNGs to PLOTS/. Still images, so GitHub shows them.
#
# WHAT IT DOES NOT DO
#   No numbers are computed here; a chart can only show what the
#   graded results already say.
#
# PROGRAMMING STYLES
#   Functional core: each draw_* takes a results dict and returns a
#     figure; main() is the only part that reads and writes.
# =====================================================================

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # draw to files; no screen in the container
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from core import config  # noqa: E402

A4 = config.RESULTS_DIR / "a4_telemetry_ids.json"
A8 = config.RESULTS_DIR / "a8_vision_ids.json"


def _table(results: dict, owner: str) -> pd.DataFrame:
    rows = []
    for name, r in results[owner].items():
        for row in r["by_attack"]:
            rows.append({"who": name, **row})
    return pd.DataFrame(rows)


def draw_telemetry(results: dict) -> plt.Figure:
    table = _table(results, "models")
    attacks = ["noise", "drift", "spike"]
    fig, axes = plt.subplots(1, len(attacks), figsize=(12, 3.6),
                             sharey=True)
    for ax, attack in zip(axes, attacks):
        part = table[table["attack"] == attack]
        for who, line in part.groupby("who"):
            ax.plot(line["strength"], line["detection_rate"], "o-",
                    label=who.upper())
        ax.set_title(attack)
        ax.set_xlabel("strength (train spreads)")
        ax.set_ylim(0, 1.02)
    axes[0].set_ylabel("detection rate")
    axes[0].legend()
    fig.suptitle("Telemetry IDS: detection vs attack strength (A4)")
    fig.tight_layout()
    return fig


def draw_images(results: dict) -> plt.Figure:
    table = pd.DataFrame(results["sweep"]).rename(
        columns={"detector": "who"})
    attacks = [("patch", "patch side (px)"),
               ("noise", "noise (std, 0-255)"),
               ("occlusion", "share of machine hidden")]
    fig, axes = plt.subplots(1, len(attacks), figsize=(13, 3.8),
                             sharey=True)
    for ax, (attack, label) in zip(axes, attacks):
        part = table[table["attack"] == attack]
        for who, line in part.groupby("who"):
            ax.plot(line["strength"], line["detection_rate"], "o-",
                    label=who, linewidth=2.5 if who == "any" else 1)
        ax.set_title(attack)
        ax.set_xlabel(label)
        ax.set_ylim(0, 1.02)
    axes[0].set_xscale("log", base=2)
    axes[0].set_ylabel("detection rate")
    axes[-1].legend(fontsize=8)
    fig.suptitle("Image IDS: detection vs attack strength, sweep "
                 "over every clean test frame (A8)")
    fig.tight_layout()
    return fig


def draw_false_alarms(results: dict) -> plt.Figure:
    det = results["detectors"]
    names = [n for n in det if n != "replay"]
    clean = [det[n]["false_alarm_rate"] for n in names]
    new = [det[n].get("new_units_false_alarm", float("nan"))
           for n in names]
    fig, ax = plt.subplots(figsize=(8, 3.6))
    x = range(len(names))
    ax.bar([i - 0.2 for i in x], clean, 0.4, label="clean test")
    ax.bar([i + 0.2 for i in x], new, 0.4, label="new units")
    ax.set_xticks(list(x), names, rotation=15)
    ax.set_ylabel("share of honest frames flagged")
    ax.set_title("False alarms: known units vs never-seen units")
    ax.legend()
    fig.tight_layout()
    return fig


def main(out: Path = config.PLOTS_DIR) -> list[Path]:
    out.mkdir(parents=True, exist_ok=True)
    saved = []
    jobs = [(A4, [("a4_telemetry_detection", draw_telemetry)]),
            (A8, [("a8_image_detection", draw_images),
                  ("a8_false_alarms", draw_false_alarms)])]
    for source, drawings in jobs:
        if not source.is_file():
            print("skipped (run its step first):", source.name)
            continue
        results = json.loads(source.read_text())
        for name, draw in drawings:
            fig = draw(results)
            path = out / f"{name}.png"
            fig.savefig(path, dpi=120)
            plt.close(fig)
            saved.append(path)
            print("saved", path)
    return saved


if __name__ == "__main__":
    main()
