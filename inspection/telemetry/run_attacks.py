# =====================================================================
# inspection/telemetry/run_attacks.py: grade the telemetry IDS (A4)
# =====================================================================
# BIG PICTURE
#   The first full answer of Project A, released as TAG v0.1: the
#   Trickster attacks the clean TEST readings, the Telemetry
#   Watchman (RF or SVM plus the bucket) screens them, and the log
#   says who was right. Three questions from PROJECT_INTENT:
#     1. How far do clean-trained models fall on tampered data?
#     2. Does the bucket lift trusted accuracy back above 90%?
#     3. RF vs SVM: which one catches more?
#
# WHAT IT DOES
#   1. Rebuilds the Step 2 split and proves the Trickster only gets
#      test rows.
#   2. Runs `rounds` independent Trickster rounds (A3).
#   3. Screens every round with both watchmen (ids.py).
#   4. Grades with inspection/grade.py and writes
#      RESULTS/a4_telemetry_ids.json and .md, plus the tamper log.
#
# WHAT IT DOES NOT DO
#   No training, no thresholds: those come from Steps 3 and 4.
#
# PROGRAMMING STYLES
#   Imperative shell: reads, calls pure functions, writes.
#   Negative space: a stream row outside the test split stops the
#     run with LeakError.
# =====================================================================

import json
from pathlib import Path

import pandas as pd

from core import config, schema, splits
from inspection import grade
from inspection.attack import log, trickster
from inspection.attack.telemetry import sensor_scale
from inspection.settings import TELEMETRY_ATTACKS
from inspection.telemetry import train
from inspection.telemetry.ids import TelemetryIDS
from inspection.telemetry.models import ModelKind

REPORT = config.RESULTS_DIR / "a4_telemetry_ids"


def attack_test_rows(
    seed: int = config.SEED,
    settings=TELEMETRY_ATTACKS,
) -> tuple[pd.DataFrame, tuple]:
    """All Trickster rounds on the test rows: (truth table, log)."""
    telemetry = schema.load_telemetry()
    split = splits.split_telemetry(telemetry.table, seed=seed)
    table = telemetry.table.set_index("row_id")
    test = table.loc[list(split.test)].reset_index()
    scale = sensor_scale(table.loc[list(split.train)])
    streams = trickster.make_streams(test, settings.stream_length,
                                     seed)
    used = {i for stream in streams for i in stream}
    if not used <= set(split.test):
        raise splits.LeakError("Trickster got a non-test row")

    frames, records = [], []
    for round_ in range(settings.rounds):
        episodes = trickster.plan_episodes(
            [len(s) for s in streams], settings.strengths,
            schema.SENSORS, settings.attack_share,
            settings.episode_min, settings.episode_max, round_, seed,
        )
        result = trickster.tamper_telemetry(
            test, streams, episodes, scale, round_, seed,
        )
        frames.append(result.table)
        records += result.records
    return pd.concat(frames, ignore_index=True), tuple(records)


def grade_model(ids: TelemetryIDS, truth: pd.DataFrame) -> dict:
    """Everything A4 asks of one watchman. Pure apart from ids."""
    decisions = ids.screen(truth)
    flags = ~decisions.trusted
    tampered = (truth["attack"] != "").to_numpy()
    right = decisions.guess == truth["sub_class"].to_numpy()
    episodes = grade.by_episode(flags, truth)
    per_episode = episodes.groupby("attack").agg(
        episodes=("caught", "size"), caught=("caught", "mean"),
        mean_delay=("delay", "mean"),
    )
    return {
        **grade.summary(flags, truth),
        # Q1: accuracy with no bucket, clean vs tampered readings.
        "accuracy_clean": float(right[~tampered].mean()),
        "accuracy_tampered": float(right[tampered].mean()),
        # Q2: accuracy on the readings the watchman still trusts.
        "trusted_accuracy": float(right[decisions.trusted].mean()),
        "trusted_share": float(decisions.trusted.mean()),
        "by_attack": grade.by_attack(flags, truth).to_dict("records"),
        "by_episode": per_episode.reset_index().to_dict("records"),
    }


def run(seed: int = config.SEED, model_dir: Path | None = None,
        report: Path = REPORT) -> dict:
    model_dir = model_dir or train.MODEL_DIR
    truth, records = attack_test_rows(seed)
    results = {
        "seed": seed, "rounds": TELEMETRY_ATTACKS.rounds,
        "readings": int(len(truth)), "models": {},
    }
    for kind in ModelKind:
        ids = TelemetryIDS.load(kind, model_dir)
        results["models"][kind.value] = grade_model(ids, truth)
    report.parent.mkdir(parents=True, exist_ok=True)
    log.save(records, report.with_name("a4_tamper_log.csv"))
    report.with_suffix(".json").write_text(
        json.dumps(results, indent=2, default=float)
    )
    report.with_suffix(".md").write_text(to_markdown(results))
    return results


def to_markdown(results: dict) -> str:
    """The A4 answers as tables. Pure."""
    models = results["models"]
    lines = [
        "# A4 telemetry IDS under attack (TAG v0.1)", "",
        f"{results['readings']} test readings over "
        f"{results['rounds']} Trickster rounds.", "",
        "| Model | Acc. clean | Acc. tampered | Trusted acc. "
        "| Kept | Detection | False alarm |",
        "|---|---|---|---|---|---|---|",
    ]
    for kind, r in models.items():
        lines.append(
            f"| {kind} | {r['accuracy_clean']:.3f} "
            f"| {r['accuracy_tampered']:.3f} "
            f"| {r['trusted_accuracy']:.3f} | {r['trusted_share']:.3f} "
            f"| {r['detection_rate']:.3f} "
            f"| {r['false_alarm_rate']:.3f} |"
        )
    lines += ["", "## Detection rate by attack and strength", "",
              "| Attack | Strength | " + " | ".join(models) + " |",
              "|---|---|" + "---|" * len(models)]
    first = next(iter(models.values()))["by_attack"]
    for i, row in enumerate(first):
        cells = [f"{m['by_attack'][i]['detection_rate']:.3f}"
                 for m in models.values()]
        lines.append(f"| {row['attack']} | {row['strength']:g} | "
                     + " | ".join(cells) + " |")
    lines += ["", "## Episodes caught and delay (readings)", "",
              "| Attack | " + " | ".join(
                  f"{k} caught | {k} delay" for k in models) + " |",
              "|---|" + "---|---|" * len(models)]
    first = next(iter(models.values()))["by_episode"]
    for i, row in enumerate(first):
        cells = []
        for m in models.values():
            e = m["by_episode"][i]
            cells += [f"{e['caught']:.3f}", f"{e['mean_delay']:.2f}"]
        lines.append(f"| {row['attack']} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def main() -> None:
    results = run()
    for kind, r in results["models"].items():
        print(f"{kind}: detection {r['detection_rate']:.3f}, "
              f"false alarm {r['false_alarm_rate']:.3f}, "
              f"accuracy on tampered {r['accuracy_tampered']:.3f}, "
              f"trusted accuracy {r['trusted_accuracy']:.3f}")
    print("saved", REPORT.with_suffix(".md"))


if __name__ == "__main__":
    main()
