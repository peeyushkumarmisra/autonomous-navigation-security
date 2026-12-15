# =====================================================================
# inspection/vision/fit_features.py: build and grade features (A5)
# =====================================================================
# BIG PICTURE
#   The A5 shell. It trains the contrastive encoder on train images,
#   fits every feature space on train images, saves them for A6 to
#   A8, and grades colour, HOG and the encoder on the Step 0 bar.
#   The grade decides which features A6 trusts for the type check.
#
# WHAT IT DOES
#   1. Image index (Step 1) and image split (Step 2).
#   2. Encoder training on TRAIN grey crops (GPU if available).
#   3. FittedFeatures on TRAIN images; saved to MODELS/vision/.
#   4. bar_grades() for each kind: train units (grouped folds) and
#      the held-out new units.
#   5. RESULTS/a5_features.json and .md.
#
# WHAT IT DOES NOT DO
#   No detector, no threshold, no attack. Validation and test images
#   are not even loaded here.
#
# PROGRAMMING STYLES
#   Imperative shell: all maths is in handcrafted.py, encoder.py and
#     features.py, which have their own tests.
# =====================================================================

import json
from pathlib import Path

from core import config, schema, splits
from inspection.settings import ENCODER, EncoderConfig
from inspection.vision import encoder as enc
from inspection.vision import handcrafted as hc
from inspection.vision.features import FittedFeatures, Kind, bar_grades

OUT = config.MODELS_DIR / "vision"
REPORT = config.RESULTS_DIR / "a5_features"


def run(seed: int = config.SEED, root: Path = config.IMAGE_DIR,
        split_cfg: config.SplitConfig = config.SPLITS,
        encoder_cfg: EncoderConfig = ENCODER,
        out: Path = OUT, report: Path = REPORT) -> dict:
    records = schema.build_image_index(root)
    split = splits.split_images(records, seed, split_cfg)
    split_id = splits.fingerprint(split)
    by_path = {r.path: r for r in records}

    train_images = hc.load_images(split.train, root)
    new_images = hc.load_images(split.new_units, root)
    model, history = enc.train_encoder(
        hc.grey_crops(train_images, encoder_cfg.crop_size),
        encoder_cfg, seed,
    )
    fitted = FittedFeatures.fit(train_images, model, split_id, seed)
    fitted.save(out)

    train_classes = [by_path[p].asset_class.value for p in split.train]
    train_units = [str(by_path[p].unit) for p in split.train]
    new_classes = [by_path[p].asset_class.value
                   for p in split.new_units]
    train_points = fitted.transform(train_images)
    new_points = fitted.transform(new_images)
    results = {
        "split_id": split_id, "seed": seed,
        "train_images": len(split.train),
        "new_unit_images": len(split.new_units),
        "held_out": list(split.held_out),
        "encoder_loss": history,
        "device": str(enc.pick_device()),
        "grades": {
            k.value: bar_grades(train_points[k], train_classes,
                                train_units, new_points[k],
                                new_classes, seed)
            for k in Kind
        },
    }
    report.parent.mkdir(parents=True, exist_ok=True)
    report.with_suffix(".json").write_text(json.dumps(results,
                                                      indent=2))
    report.with_suffix(".md").write_text(to_markdown(results))
    return results


def to_markdown(results: dict) -> str:
    """The A5 grades as one table. Pure."""
    loss = results["encoder_loss"]
    lines = [
        "# A5 image features on the Step 0 bar", "",
        f"Split `{results['split_id']}`: {results['train_images']} "
        f"train images; new units {', '.join(results['held_out'])} "
        f"({results['new_unit_images']} images).",
        f"Encoder loss {loss[0]:.3f} -> {loss[-1]:.3f} over "
        f"{len(loss)} epochs on {results['device']}.", "",
        "Bar: unit split >= 0.80, ARI >= 0.80, matched acc >= 0.90.",
        "", "| Feature | Unit CV | New units | ARI | Matched acc "
        "| NMI vs unit | Passes |",
        "|---|---|---|---|---|---|---|",
    ]
    for kind, g in results["grades"].items():
        lines.append(
            f"| {kind} | {g['unit_cv']:.3f} | {g['new_units']:.3f} "
            f"| {g['ari']:.3f} | {g['matched_accuracy']:.3f} "
            f"| {g['nmi_vs_unit']:.3f} | {g['passes_bar']} |"
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    results = run()
    for kind, g in results["grades"].items():
        print(f"{kind:8s} unit CV {g['unit_cv']:.3f}  new units "
              f"{g['new_units']:.3f}  ARI {g['ari']:.3f}  "
              f"passes bar: {g['passes_bar']}")
    print("saved", OUT, "and", REPORT.with_suffix(".md"))


if __name__ == "__main__":
    main()
