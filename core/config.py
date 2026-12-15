# =====================================================================
# core/config.py: every path, seed and setting in one place
# =====================================================================
# BIG PICTURE
#   Every other file asks this one "where is the data?" and "which
#   number do I use?". When a number changes, it changes here once,
#   and the whole project follows. Results stay repeatable because
#   the seed and every split size live in one file under Git.
#
# WHAT IT DOES
#   - Finds the project root from this file's own location, so the
#     code runs the same in the container and in pytest.
#   - Names every folder: DATA (raw, read only), MODELS, RESULTS.
#   - Holds the data-gate rule for known bad rows (Step 1), the split
#     settings (Step 2), the model settings (Step 3) and the reject
#     settings (Step 4).
#
# WHAT IT DOES NOT DO
#   - It reads no files and creates no folders. It only names them.
#   - It holds no logic. Rules that use these numbers live in
#     core/schema.py, core/splits.py and inspection/telemetry/.
#
# PROGRAMMING STYLES
#   Type-driven design: settings are frozen dataclasses, so a typo in
#     a setting name fails at once and nothing can change a setting
#     while the program runs.
#   Design by contract: each settings class checks its own numbers in
#     __post_init__. A split fraction of 1.5 stops the program here,
#     not three steps later as a strange score.
# =====================================================================

from dataclasses import dataclass
from pathlib import Path

# ---------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------
# This file sits in <root>/core/, so the root is two levels up. Built
# from __file__, not from the current folder, so "python -m ..." and
# pytest find the same DATA folder wherever they start.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "DATA"
TELEMETRY_CSV = DATA_DIR / "dungeon_sensorstats.csv"
IMAGE_DIR = DATA_DIR / "dungeon_images_colour80"
# Outputs. All three are git-ignored: they can be rebuilt from DATA
# and the code, so they never go to GitHub.
MODELS_DIR = PROJECT_ROOT / "MODELS"
RESULTS_DIR = PROJECT_ROOT / "RESULTS"
PLOTS_DIR = PROJECT_ROOT / "PLOTS"

# ---------------------------------------------------------------------
# Repeatability
# ---------------------------------------------------------------------
SEED = 42

# ---------------------------------------------------------------------
# Step 1: the data gate
# ---------------------------------------------------------------------
IMAGE_SHAPE = (80, 80, 3)

# Rows found bad in the Step 0 EDA. The key is row_id (the row's
# position in the CSV, counted from 0). The gate drops these rows and
# reports them by id, so the decision is visible, never silent.
QUARANTINE_ROWS: dict[int, str] = {
    8306: (
        "PLC noise_db 52.10412 is off the 0.5 dB grid every other "
        "reading follows; the next loudest PLC reads 29.0 (EDA F6)"
    ),
}


# ---------------------------------------------------------------------
# Step 2: fair splits
# ---------------------------------------------------------------------
@dataclass(frozen=True)
class SplitConfig:
    """
    How data is shared out between train, validation and test.

    Train fits models. Validation sets thresholds (Step 4). Test is
    touched only to grade.
    """

    val_frac: float = 0.15
    test_frac: float = 0.15
    # A unit held aside as "new equipment" needs at least this many
    # frames. At a 1% false-alarm budget, 100 frames is the least
    # that can show even one false alarm. Smaller units would give a
    # rate made of one or two images. Drones pass with units A and D.
    min_holdout_frames: int = 100
    # A known unit is cut into train | val | test blocks only if it
    # has this many frames. Smaller units (drone B, C, E, F hold 1 or
    # 2 frames) go to train whole, so the model still knows them.
    min_block_frames: int = 20
    # Frames dropped at each block border. Step 0 found 239 next-frame
    # pairs that are almost identical. A gap of one frame means no
    # such pair can sit on both sides of a border.
    gap_frames: int = 1

    def __post_init__(self) -> None:
        # Contract: each share is a real fraction, and train keeps
        # the majority. A broken setting stops the run here.
        for name in ("val_frac", "test_frac"):
            value = getattr(self, name)
            if not 0.0 < value < 0.5:
                raise ValueError(f"{name} must be in (0, 0.5)")
        if self.val_frac + self.test_frac >= 0.5:
            raise ValueError("train must keep more than half the data")
        if self.min_holdout_frames < 1 or self.min_block_frames < 3:
            raise ValueError("frame limits are too small")
        if self.gap_frames < 0:
            raise ValueError("gap_frames cannot be negative")

SPLITS = SplitConfig()


# ---------------------------------------------------------------------
# Step 3: telemetry models (A1)
# ---------------------------------------------------------------------
@dataclass(frozen=True)
class TelemetryModelConfig:
    """
    Fixed settings for the two telemetry models.

    Fixed, not tuned: A1 is a baseline. Tuning on validation data
    here would use up the rows that are needed for thresholds later.
    """

    # Random forest: 300 trees is past the point where more trees
    # stop changing the score on 7 features.
    rf_trees: int = 300
    # RBF-SVM: C is the cost of a wrong side of the margin. "scale"
    # sets the kernel width from the data's own spread after the
    # scaler, so no hand-picked width.
    svm_c: float = 10.0
    svm_gamma: str = "scale"
    # "balanced" weights each sub-class by 1 / its size. The override
    # arm class has 500 rows against about 2,000 for others, and
    # without this the models would care less about it.
    class_weight: str = "balanced"

    def __post_init__(self) -> None:
        if self.rf_trees < 1 or self.svm_c <= 0:
            raise ValueError("rf_trees and svm_c must be positive")

TELEMETRY_MODEL = TelemetryModelConfig()


# ---------------------------------------------------------------------
# Step 4: the reject option (A2)
# ---------------------------------------------------------------------
@dataclass(frozen=True)
class RejectConfig:
    """How the "suspicious" bucket is set from clean data."""

    # Share of CLEAN validation rows allowed into the bucket. This is
    # the false-alarm budget: 1 clean reading in 100 gets flagged.
    target_rate: float = 0.01
    # Bins for the calibration check (expected calibration error).
    calibration_bins: int = 10
    # Above this error, the model's probabilities should not be read
    # as "how sure it is". The threshold still works, because it is
    # a rank of clean scores, but the report flags it.
    max_ece: float = 0.05

    def __post_init__(self) -> None:
        if not 0.0 < self.target_rate < 0.5:
            raise ValueError("target_rate must be in (0, 0.5)")
        if self.calibration_bins < 2 or not 0 < self.max_ece < 1:
            raise ValueError("bad calibration settings")

REJECT = RejectConfig()
