# =====================================================================
# inspection/telemetry/fit_reject.py: set and grade the A2 bucket
# =====================================================================
# BIG PICTURE
#   reject.py holds the rules; this file runs them on the real
#   models from Step 3. It sets each model's threshold from clean
#   validation rows, then checks on clean test rows that about 1%
#   land in the bucket. That 1% is the false-alarm cost every attack
#   result in A4 is weighed against.
#
# WHAT IT DOES
#   1. Loads the Step 3 models and rebuilds the same split.
#   2. Refuses to go on if a model was trained on another split:
#      its "validation" rows could then be its own training rows.
#   3. Calibration check on val, threshold on val, grade on test.
#   4. Saves MODELS/telemetry/thresholds.json and
#      RESULTS/a2_reject.json and .md.
#
# WHAT IT DOES NOT DO
#   - It does not train. Run Step 3 (train.py) first.
#   - It uses no tampered data. Attacks start in A3.
#
# PROGRAMMING STYLES
#   Imperative shell: reads, calls the pure functions in reject.py,
#     writes. All maths lives in reject.py, where it is tested;
#     to_markdown() here only formats numbers.
#   Design by contract: the split check in step 2 above.
# =====================================================================

import json

from core import config, schema, splits
from inspection.telemetry import reject, train
from inspection.telemetry.models import ModelKind, TelemetryModel

THRESHOLDS = train.MODEL_DIR / "thresholds.json"
REPORT = config.RESULTS_DIR / "a2_reject"


class SplitMismatchError(RuntimeError):
    """A model and the current split do not belong together."""


def run(seed: int = config.SEED) -> dict:
    """Threshold from clean val, graded on clean test, then saved."""
    settings = config.REJECT
    telemetry = schema.load_telemetry()
    split = splits.split_telemetry(telemetry.table, seed=seed)
    split_id = splits.fingerprint(split)
    table = telemetry.table.set_index("row_id")
    val = table.loc[list(split.val)]
    test = table.loc[list(split.test)]

    results = {"split_id": split_id,
               "target_rate": settings.target_rate, "models": {}}
    thresholds = {}
    for kind in ModelKind:
        model = TelemetryModel.load(train.model_path(kind))
        if model.split_id != split_id:
            raise SplitMismatchError(
                f"{kind} trained on split {model.split_id}, current "
                f"split is {split_id}. Re-run Step 3 first."
            )
        val_proba = model.predict_proba(val)
        check = reject.calibration(
            val["sub_class"], val_proba, model.classes,
            settings.calibration_bins,
        )
        threshold = reject.fit_threshold(val_proba,
                                         settings.target_rate)
        thresholds[kind.value] = threshold
        on_val = reject.apply_reject(val_proba, model.classes,
                                     threshold)
        on_test = reject.apply_reject(model.predict_proba(test),
                                      model.classes, threshold)
        results["models"][kind.value] = {
            "threshold": threshold,
            "val_ece": check.ece,
            "val_brier": check.brier,
            "calibrated": check.ece <= settings.max_ece,
            "val": reject.grade(val["sub_class"], on_val),
            "test": reject.grade(test["sub_class"], on_test),
        }

    THRESHOLDS.parent.mkdir(parents=True, exist_ok=True)
    THRESHOLDS.write_text(json.dumps(
        {"split_id": split_id, "thresholds": thresholds}, indent=2,
    ))
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.with_suffix(".json").write_text(json.dumps(results, indent=2))
    REPORT.with_suffix(".md").write_text(to_markdown(results))
    return results


def to_markdown(results: dict) -> str:
    """The A2 result as a short table. Pure."""
    lines = [
        "# A2 reject option (clean data only)",
        "",
        f"Split `{results['split_id']}`. Budget: "
        f"{results['target_rate']:.0%} of clean validation rows.",
        "",
        "| Model | Threshold | Val ECE | Test in bucket "
        "| Test trusted acc | Errors caught / missed |",
        "|---|---|---|---|---|---|",
    ]
    for kind, r in results["models"].items():
        t = r["test"]
        lines.append(
            f"| {kind} | {r['threshold']:.4f} | {r['val_ece']:.4f} "
            f"| {t['suspicious_rate']:.2%} "
            f"| {t['trusted_accuracy']:.4f} "
            f"| {t['errors_caught']} / {t['errors_missed']} |"
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    results = run()
    for kind, r in results["models"].items():
        print(f"{kind}: threshold {r['threshold']:.4f}, "
              f"val ECE {r['val_ece']:.4f}, "
              f"clean test in bucket "
              f"{r['test']['suspicious_rate']:.2%}")
    print("saved", THRESHOLDS, "and", REPORT.with_suffix(".md"))


if __name__ == "__main__":
    main()
