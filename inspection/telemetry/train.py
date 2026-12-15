# =====================================================================
# inspection/telemetry/train.py: fit and grade the A1 baseline
# =====================================================================
# BIG PICTURE
#   The first real result of Group A: how well do clean-trained RF
#   and SVM tell the 7 sub-classes apart from the 7 sensors alone?
#   This number is the "before" that every attack in A3/A4 is
#   measured against, so it must be fair and repeatable.
#
# WHAT IT DOES
#   1. Loads clean telemetry through the gate (core/schema.py).
#   2. Splits it with the shared split (core/splits.py).
#   3. Fits RF and SVM on train only.
#   4. Grades both on val and test: balanced accuracy, plus
#      precision, recall and F1 for every sub-class.
#   5. Saves models to MODELS/telemetry/ and the baseline to
#      RESULTS/a1_telemetry_baseline.json and .md.
#
# WHAT IT DOES NOT DO
#   - No tuning on val or test. Settings are fixed in config.
#   - No tampered data. Attacks start in A3.
#   - No reject option. That is Step 4.
#
# PROGRAMMING STYLES
#   Functional core, imperative shell: evaluate() and to_markdown()
#     are pure and tested; run() and main() are the thin shell that
#     reads, fits and writes.
# =====================================================================

import json
import time
from pathlib import Path
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)

from core import config, schema, splits
from inspection.telemetry.models import FEATURES, ModelKind
from inspection.telemetry.models import TelemetryModel

MODEL_DIR                   = config.MODELS_DIR / "telemetry"
REPORT                      = config.RESULTS_DIR / "a1_telemetry_baseline"

# The legacy numbers, kept only to show why they are not comparable.
LEGACY_NOTE = (
    "Legacy (commit ef96b72): RF 0.9995, SVM 0.9975 plain accuracy. "
    "Not a fair comparison: 5 classes not 7, risk_index used as a "
    "feature (a perfect robot-arm shortcut), blanks filled with 0, "
    "and no separate test set for thresholds."
)

def model_path(kind: ModelKind) -> Path:
    return MODEL_DIR / f"{kind.value}.joblib"

def evaluate(y_true, y_pred, classes: tuple[str, ...]) -> dict:
    """All grades for one model on one split. Pure: no I/O."""
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=list(classes), zero_division=0,
    )
    return {
        # Balanced accuracy is the mean recall over classes, so the
        # 492 override arms count as much as the 1,959 drones.
        "balanced_accuracy": float(
            balanced_accuracy_score(y_true, y_pred)
        ),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "per_class": {
            name: {
                "precision": float(precision[i]),
                "recall": float(recall[i]),
                "f1": float(f1[i]),
                "support": int(support[i]),
            }
            for i, name in enumerate(classes)
        },
        "confusion": confusion_matrix(
            y_true, y_pred, labels=list(classes)
        ).tolist(),
    }


def to_markdown(results: dict) -> str:
    """The baseline as a short table for RESULTS/. Pure."""
    lines = [
        "# A1 telemetry baseline (clean data, 7 sub-classes)",
        "",
        f"Split id `{results['split_id']}`, seed {results['seed']}, "
        f"features: {', '.join(results['features'])}.",
        "",
        "| Model | Val bal. acc | Test bal. acc | Test acc "
        "| Fit s |",
        "|---|---|---|---|---|",
    ]
    for kind, r in results["models"].items():
        lines.append(
            f"| {kind} | {r['val']['balanced_accuracy']:.4f} "
            f"| {r['test']['balanced_accuracy']:.4f} "
            f"| {r['test']['accuracy']:.4f} | {r['fit_seconds']:.1f} |"
        )
    lines += ["", "## Test recall per sub-class", "",
              "| Sub-class | " + " | ".join(results["models"]) + " |",
              "|---|" + "---|" * len(results["models"])]
    first = next(iter(results["models"].values()))
    for name in first["test"]["per_class"]:
        cells = [f"{r['test']['per_class'][name]['recall']:.4f}"
                 for r in results["models"].values()]
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    lines += ["", results["legacy_note"], ""]
    return "\n".join(lines)


def run(seed: int = config.SEED) -> dict:
    """Fit both models on train, grade on val and test, save all."""
    telemetry = schema.load_telemetry()
    split = splits.split_telemetry(telemetry.table, seed=seed)
    split_id = splits.fingerprint(split)
    table = telemetry.table.set_index("row_id")
    parts = {name: table.loc[list(getattr(split, name))]
             for name in ("train", "val", "test")}

    results = {
        "seed": seed, "split_id": split_id,
        "features": list(FEATURES),
        "gate": telemetry.report.summary(),
        "rows": {k: len(v) for k, v in parts.items()},
        "legacy_note": LEGACY_NOTE, "models": {},
    }
    for kind in ModelKind:
        model = TelemetryModel(kind, seed)
        start = time.perf_counter()
        model.fit(parts["train"], parts["train"]["sub_class"],
                  split_id)
        seconds = time.perf_counter() - start
        model.save(model_path(kind))
        results["models"][kind.value] = {
            "fit_seconds": seconds,
            **{name: evaluate(parts[name]["sub_class"],
                              model.predict(parts[name]),
                              model.classes)
               for name in ("val", "test")},
        }

    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.with_suffix(".json").write_text(
        json.dumps(results, indent=2)
    )
    REPORT.with_suffix(".md").write_text(to_markdown(results))
    return results


def main() -> None:
    results = run()
    print(results["gate"])
    print("rows:", results["rows"], "split id:", results["split_id"])
    for kind, r in results["models"].items():
        print(f"{kind}: val {r['val']['balanced_accuracy']:.4f}  "
              f"test {r['test']['balanced_accuracy']:.4f}  "
              f"(balanced accuracy)")
    print("saved", MODEL_DIR, "and", REPORT.with_suffix(".md"))


if __name__ == "__main__":
    main()
