# =====================================================================
# inspection/vision/fit_detectors.py: fit and check detectors (A6)
# =====================================================================
# BIG PICTURE
#   The A6 shell. With the A5 features in hand, it fits what normal
#   looks like (train), draws each alarm line (clean validation), and
#   checks the cost of those lines before any attack: false alarms on
#   clean test frames of known units, and on new units, which are
#   honest machines nothing was fitted on (the new-unit test).
#
# WHAT IT DOES
#   1. Loads the A5 features for the current split (refuses others).
#   2. VisionIDS.fit on TRAIN images; set_alarms on VAL images.
#   3. False-alarm rates on clean TEST and NEW-UNIT images.
#   4. DEC cluster quality on train (ARI vs class), for the D20 rule.
#   5. Saves MODELS/vision/detectors.joblib and dec.pt, and
#      RESULTS/a6_detectors.json and .md.
#
# WHAT IT DOES NOT DO
#   No attacks. Those come in A7 and are graded in A8.
#
# PROGRAMMING STYLES
#   Imperative shell: the maths is in clusters.py, dec.py,
#     outlier.py and ids.py, which have their own tests.
# =====================================================================

import json
from pathlib import Path

import numpy as np
from sklearn.metrics import adjusted_rand_score

from core import config, schema, splits
from inspection.settings import DEC, DecConfig
from inspection.vision import dec as dec_module
from inspection.vision import handcrafted as hc
from inspection.vision.features import FittedFeatures
from inspection.vision.fit_features import OUT
from inspection.vision.ids import Detector, VisionIDS

REPORT = config.RESULTS_DIR / "a6_detectors"


def load_part(paths, by_path, root: Path):
    """Pixels plus the registry's unit and class for each path."""
    images = hc.load_images(paths, root)
    units = [str(by_path[p].unit) for p in paths]
    classes = [by_path[p].asset_class.value for p in paths]
    return images, units, classes


def run(seed: int = config.SEED, root: Path = config.IMAGE_DIR,
        split_cfg: config.SplitConfig = config.SPLITS,
        dec_cfg: DecConfig = DEC, folder: Path = OUT,
        report: Path = REPORT) -> dict:
    records = schema.build_image_index(root)
    split = splits.split_images(records, seed, split_cfg)
    split_id = splits.fingerprint(split)
    by_path = {r.path: r for r in records}
    features = FittedFeatures.load(folder, split_id)

    parts = {name: load_part(getattr(split, name), by_path, root)
             for name in ("train", "val", "test", "new_units")}
    ids = VisionIDS.fit(features, *parts["train"], seed, dec_cfg)
    scores = {name: ids.score(*parts[name])
              for name in ("val", "test", "new_units")}
    ids.set_alarms(scores["val"])
    ids.save(folder)

    crops = hc.grey_crops(parts["train"][0],
                          features.encoder.cfg.crop_size)
    dec_clusters = dec_module.predict(ids.dec, crops).argmax(axis=1)
    results = {
        "split_id": split_id,
        "known_units_with_baseline": len(ids.unit_check.known_units),
        "dec_train_ari": float(adjusted_rand_score(
            parts["train"][2], dec_clusters)),
        "detectors": {},
    }
    for d in Detector:
        alarm = ids.alarms[d]
        row = {"threshold": alarm.threshold}
        for name in ("val", "test", "new_units"):
            values = scores[name][d.value].to_numpy()
            checked = alarm.checked(values)
            flags = alarm.flags(values)
            row[f"{name}_checked"] = float(checked.mean())
            row[f"{name}_false_alarm"] = (
                float(flags[checked].mean()) if checked.any()
                else float("nan"))
        results["detectors"][d.value] = row
    report.parent.mkdir(parents=True, exist_ok=True)
    report.with_suffix(".json").write_text(json.dumps(results,
                                                      indent=2))
    report.with_suffix(".md").write_text(to_markdown(results))
    return results


def to_markdown(results: dict) -> str:
    """Clean-data cost of each alarm line. Pure."""
    lines = [
        "# A6 image detectors on clean data", "",
        f"Split `{results['split_id']}`. Units with a colour "
        f"baseline: {results['known_units_with_baseline']}. "
        f"DEC train ARI vs class: {results['dec_train_ari']:.3f}.",
        "", "False alarms = share of CLEAN images flagged. New units "
        "are honest machines never seen in fitting.", "",
        "| Detector | Threshold | Val | Test | New units "
        "| New units checked |",
        "|---|---|---|---|---|---|",
    ]
    for name, r in results["detectors"].items():
        new = r["new_units_false_alarm"]
        new_text = "no baseline" if np.isnan(new) else f"{new:.3f}"
        lines.append(
            f"| {name} | {r['threshold']:.4g} "
            f"| {r['val_false_alarm']:.3f} "
            f"| {r['test_false_alarm']:.3f} | {new_text} "
            f"| {r['new_units_checked']:.2f} |"
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    results = run()
    for name, r in results["detectors"].items():
        print(f"{name:13s} clean test false alarm "
              f"{r['test_false_alarm']:.3f}  new units "
              f"{r['new_units_false_alarm']:.3f}")
    print("saved", OUT, "and", REPORT.with_suffix(".md"))


if __name__ == "__main__":
    main()
