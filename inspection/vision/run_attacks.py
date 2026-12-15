# =====================================================================
# inspection/vision/run_attacks.py: grade the image IDS (A8)
# =====================================================================
# BIG PICTURE
#   The camera half of TAG v0.2. The Trickster attacks the clean
#   TEST visits of known units; the Image Watchman (A6) and the
#   replay check (A7) look at every frame; the log says who was
#   right. It answers the A8 questions:
#     - GMM (unit and type checks) vs DEC as detectors
#     - the smallest patch each detector catches
#     - replay and impersonation catch rates
#     - the new-unit test: do honest, never-seen machines raise
#       false alarms?
#
# WHAT IT DOES
#   1. Loads the A6 detectors for the current split.
#   2. Sets the replay line from clean VALIDATION visits.
#   3. Runs `rounds` camera Trickster rounds on TEST visits.
#   4. Scores and flags every frame with every detector; "any" is
#      the whole watchman (any one alarm).
#   5. Sweep: every clean test frame gets each pixel attack at each
#      strength once (the smallest-patch answer).
#   6. Grades with inspection/grade.py; scores new units, clean.
#   7. Writes RESULTS/a8_vision_ids.json and .md, the log, and the
#      replay line to MODELS/vision/replay.json for the Verdict.
#
# WHAT IT DOES NOT DO
#   No fitting of normal models (A6) and no plotting (plots.py).
#
# PROGRAMMING STYLES
#   Imperative shell: reads, calls pure code, writes.
#   Negative space: the Trickster gets test frames only; the replay
#     line comes from validation frames only.
# =====================================================================

import json
from pathlib import Path

import numpy as np
import pandas as pd

from core import config, schema, splits
from inspection import grade
from inspection.attack import log
from inspection.attack.trickster import plan_episodes
from inspection.attack.vision import CAMERA, tamper_camera
from inspection.settings import (
    CAMERA_ATTACKS,
    DETECTORS,
    CameraAttackConfig,
)
from inspection.vision import handcrafted as hc
from inspection.vision.fit_features import OUT
from inspection.vision.ids import VisionIDS
from inspection.vision.outlier import Alarm, fit_threshold
from inspection.vision.sequence import replay_scores

REPORT = config.RESULTS_DIR / "a8_vision_ids"
# "Caught" for the smallest-patch question: flagged at least half
# the time at that size.
CAUGHT = 0.5


def visits(paths, by_path) -> tuple[tuple[str, ...], ...]:
    """One stream per unit: its frames in frame order."""
    units: dict[str, list] = {}
    for p in paths:
        units.setdefault(str(by_path[p].unit), []).append(p)
    return tuple(
        tuple(sorted(group, key=lambda p: by_path[p].frame))
        for _, group in sorted(units.items())
    )


def stream_ids(streams) -> np.ndarray:
    return np.repeat(np.arange(len(streams)), [len(s) for s in streams])


def replay_alarm(streams, root: Path, window: int) -> Alarm:
    """Replay line from CLEAN validation visits only."""
    images = hc.load_images([p for s in streams for p in s], root)
    scores = replay_scores(images, stream_ids(streams), window)
    return Alarm("replay", fit_threshold(scores,
                                         DETECTORS.false_alarm))


def flag_frames(ids: VisionIDS, replay: Alarm, images, truth,
                window: int) -> pd.DataFrame:
    """Every detector's flags for frames in stream order."""
    scores = ids.score(images, truth["unit"], truth["asset_class"])
    flags = ids.flags(scores)
    flags["replay"] = replay.flags(
        replay_scores(images, truth["stream"], window))
    flags["any"] = flags.any(axis=1)
    return flags


# Pixel attacks graded by a sweep: every clean test frame gets each
# attack at each strength once. Random episodes give only a dozen
# frames per strength; the sweep gives over a thousand, so the
# smallest-patch answer is not luck.
SWEPT = ("patch", "noise", "occlusion")


def sweep(ids: VisionIDS, images: np.ndarray, units, classes,
          cam: CameraAttackConfig, seed: int) -> pd.DataFrame:
    """Detection rate of every detector at every pixel strength."""
    rows = []
    for a, attack in enumerate(SWEPT):
        for s, strength in enumerate(cam.strengths[attack]):
            rng = np.random.default_rng([seed, a, s])
            hit = np.stack([CAMERA[attack](image, strength, rng)
                            for image in images])
            flags = ids.flags(ids.score(hit, units, classes))
            flags["any"] = flags.any(axis=1)
            for name in flags.columns:
                rows.append({"detector": name, "attack": attack,
                             "strength": strength,
                             "items": len(images),
                             "detection_rate":
                                 float(flags[name].mean())})
    return pd.DataFrame(rows)


def smallest_caught(table: pd.DataFrame, detector: str) -> float:
    """Smallest patch side flagged at least CAUGHT of the time."""
    patch = table[(table["detector"] == detector)
                  & (table["attack"] == "patch")
                  & (table["detection_rate"] >= CAUGHT)]
    return float(patch["strength"].min()) if len(patch) else np.nan


def run(seed: int = config.SEED, root: Path = config.IMAGE_DIR,
        split_cfg: config.SplitConfig = config.SPLITS,
        cam: CameraAttackConfig = CAMERA_ATTACKS,
        folder: Path = OUT, report: Path = REPORT) -> dict:
    records = schema.build_image_index(root)
    split = splits.split_images(records, seed, split_cfg)
    split_id = splits.fingerprint(split)
    by_path = {r.path: r for r in records}
    ids = VisionIDS.load(folder, split_id)
    replay = replay_alarm(visits(split.val, by_path), root,
                          cam.replay_window)

    streams = visits(split.test, by_path)
    test_paths = [p for s in streams for p in s]
    pixels = dict(zip(test_paths, hc.load_images(test_paths, root)))
    unit_of = {p: str(by_path[p].unit) for p in test_paths}
    class_of = {p: by_path[p].asset_class.value for p in test_paths}

    truths, all_flags, records_out = [], [], []
    for round_ in range(cam.rounds):
        episodes = plan_episodes(
            [len(s) for s in streams], cam.strengths, ("",),
            cam.attack_share, cam.episode_min, cam.episode_max,
            round_, seed,
        )
        result = tamper_camera(streams, pixels, unit_of, class_of,
                               episodes, round_, seed)
        truths.append(result.truth)
        all_flags.append(flag_frames(ids, replay, result.images,
                                     result.truth, cam.replay_window))
        records_out += result.records
    truth = pd.concat(truths, ignore_index=True)
    flags = pd.concat(all_flags, ignore_index=True)

    new_paths = list(split.new_units)
    new_images = hc.load_images(new_paths, root)
    new_scores = ids.score(
        new_images, [str(by_path[p].unit) for p in new_paths],
        [by_path[p].asset_class.value for p in new_paths])
    new_flags = ids.flags(new_scores)
    new_checked = np.isfinite(new_scores.to_numpy())

    swept = sweep(ids, np.stack([pixels[p] for p in test_paths]),
                  [unit_of[p] for p in test_paths],
                  [class_of[p] for p in test_paths], cam, seed)

    results = {"split_id": split_id, "rounds": cam.rounds,
               "frames": int(len(truth)),
               "replay_threshold": replay.threshold,
               "sweep": swept.to_dict("records"), "detectors": {}}
    for name in flags.columns:
        column = flags[name].to_numpy()
        table = grade.by_attack(column, truth)
        row = {**grade.summary(column, truth),
               "by_attack": table.to_dict("records"),
               "smallest_patch": smallest_caught(swept, name)}
        if name in new_flags.columns:
            ok = new_checked[:, list(new_flags.columns).index(name)]
            row["new_units_checked"] = float(ok.mean())
            row["new_units_false_alarm"] = (
                float(new_flags[name].to_numpy()[ok].mean())
                if ok.any() else float("nan"))
        results["detectors"][name] = row
    per_episode = grade.by_episode(flags["any"].to_numpy(), truth)
    results["episodes_any"] = per_episode.groupby("attack").agg(
        episodes=("caught", "size"), caught=("caught", "mean"),
        mean_delay=("delay", "mean"),
    ).reset_index().to_dict("records")
    any_new = new_flags.drop(columns=["unit_colour"]).any(axis=1)
    results["detectors"]["any"]["new_units_false_alarm"] = float(
        any_new.mean())

    # The replay line is part of the watchman: saved next to the
    # other detectors so the Verdict can load it.
    (folder / "replay.json").write_text(json.dumps({
        "split_id": split_id, "threshold": replay.threshold,
        "window": cam.replay_window}))
    report.parent.mkdir(parents=True, exist_ok=True)
    log.save(tuple(records_out), report.with_name("a8_tamper_log.csv"))
    report.with_suffix(".json").write_text(
        json.dumps(results, indent=2, default=float))
    report.with_suffix(".md").write_text(to_markdown(results))
    return results


def _fmt(value) -> str:
    return "-" if value is None or np.isnan(value) else f"{value:.3f}"


def to_markdown(results: dict) -> str:
    """The A8 answers as tables. Pure."""
    det = results["detectors"]
    names = list(det)
    lines = [
        "# A8 image IDS under attack (TAG v0.2)", "",
        f"{results['frames']} test frames over {results['rounds']} "
        "Trickster rounds. \"any\" = the whole watchman.", "",
        "| Detector | Detection | False alarm (clean test) "
        "| False alarm (new units) | Smallest patch caught |",
        "|---|---|---|---|---|",
    ]
    for name in names:
        r = det[name]
        patch = r["smallest_patch"]
        lines.append(
            f"| {name} | {_fmt(r['detection_rate'])} "
            f"| {_fmt(r['false_alarm_rate'])} "
            f"| {_fmt(r.get('new_units_false_alarm'))} "
            f"| {'none' if np.isnan(patch) else f'{patch:g} px'} |")
    swept = pd.DataFrame(results["sweep"]).pivot_table(
        index=["attack", "strength"], columns="detector",
        values="detection_rate", sort=False)
    columns = [n for n in names if n in swept.columns]
    lines += ["", "## Strength sweep (every clean test frame, each "
              "pixel attack once)", "",
              "| Attack | Strength | " + " | ".join(columns) + " |",
              "|---|---|" + "---|" * len(columns)]
    for (attack, strength), row in swept.iterrows():
        cells = [_fmt(row[n]) for n in columns]
        lines.append(f"| {attack} | {strength:g} | "
                     + " | ".join(cells) + " |")
    lines += ["", "## Trickster rounds: detection by attack", "",
              "| Attack | Strength | " + " | ".join(names) + " |",
              "|---|---|" + "---|" * len(names)]
    for i, row in enumerate(det[names[0]]["by_attack"]):
        cells = [_fmt(det[n]["by_attack"][i]["detection_rate"])
                 for n in names]
        lines.append(f"| {row['attack']} | {row['strength']:g} | "
                     + " | ".join(cells) + " |")
    lines += ["", "## Episodes caught by the whole watchman", "",
              "| Attack | Episodes | Caught | Mean delay (frames) |",
              "|---|---|---|---|"]
    for row in results["episodes_any"]:
        lines.append(f"| {row['attack']} | {row['episodes']} "
                     f"| {_fmt(row['caught'])} "
                     f"| {_fmt(row['mean_delay'])} |")
    return "\n".join(lines) + "\n"


def main() -> None:
    results = run()
    for name, r in results["detectors"].items():
        print(f"{name:13s} detection {r['detection_rate']:.3f}  "
              f"false alarm {r['false_alarm_rate']:.3f}")
    print("saved", REPORT.with_suffix(".md"))


if __name__ == "__main__":
    main()
