# =====================================================================
# inspection/vision/test_run_attacks.py: the A8 shell
# =====================================================================
# BIG PICTURE
#   The A8 shell produces the headline image results. This test runs
#   it on the fake set (after the fake A5 and A6) and checks the
#   parts that must hold whatever the data: the log matches the
#   truth, an exact replay is always caught, every detector is
#   graded, and the replay line is saved for the Verdict.
#
# WHAT IT DOES
#   visits() ordering, then run() into the fake model folder.
#
# WHAT IT DOES NOT DO
#   It does not check real detection rates (RESULTS/a8_*.md).
#
# PROGRAMMING STYLES
#   Negative space: replay frames are exact copies, so the replay
#     check must catch every one of them.
# =====================================================================

import json

import pandas as pd

from core import schema, splits
from inspection.vision import run_attacks


def test_visits_are_units_in_frame_order(fake_image_root, tiny):
    records = schema.build_image_index(fake_image_root)
    split = splits.split_images(records, 42, tiny.split)
    by_path = {r.path: r for r in records}
    streams = run_attacks.visits(split.test, by_path)
    for stream in streams:
        assert len({str(by_path[p].unit) for p in stream}) == 1
        frames = [by_path[p].frame for p in stream]
        assert frames == sorted(frames)


def test_a8_shell_on_fake_images(fake_models, fake_image_root, tiny):
    folder = fake_models.folder
    results = run_attacks.run(root=fake_image_root,
                              split_cfg=tiny.split, cam=tiny.camera,
                              folder=folder, report=folder / "a8")
    detectors = results["detectors"]
    assert {"unit_colour", "type_hog", "type_encoder", "dec",
            "replay", "any"} == set(detectors)
    replay = [row for row in detectors["replay"]["by_attack"]
              if row["attack"] == "replay"]
    if replay:
        assert replay[0]["detection_rate"] == 1.0
    log = pd.read_csv(folder / "a8_tamper_log.csv")
    tampered = sum(row["items"] for row in
                   detectors["any"]["by_attack"])
    assert len(log) == tampered
    saved = json.loads((folder / "replay.json").read_text())
    assert saved["threshold"] == results["replay_threshold"]
