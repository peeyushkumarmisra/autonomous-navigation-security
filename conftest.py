# =====================================================================
# conftest.py: shared test fixtures (fake data and real data)
# =====================================================================
# BIG PICTURE
#   Tests need data. Most tests use tiny fake data built in a temp
#   folder, so they run in a second and can plant faults on purpose.
#   A few tests check the real DATA/ folder against the numbers Step
#   0 found. Those skip themselves when DATA/ is absent, so the rest
#   of the suite still runs on a machine without the data.
#
# WHAT IT DOES
#   - raw_rows: a small valid raw table (4 rows per class).
#   - write_csv / write_images: build fake raw data in tmp_path.
#   - real_telemetry / real_index: load the real data once per test
#     session, so the 8,018 images are read one time, not per test.
#
# WHAT IT DOES NOT DO
#   It never writes inside the project. Fake data lives in pytest's
#   temp folders and is deleted by pytest.
#
# PROGRAMMING STYLES
#   Functional core: each helper builds files from its arguments and
#     returns the path; no hidden shared state between tests.
# =====================================================================

from core import config, schema
from pathlib import Path
import imageio.v3 as iio
import pandas as pd
import numpy as np
import pytest

# One fake reading per raw class, plus the flags it may carry. Values
# are on the same scale as the real CSV, so models can still learn.
FAKE_ROWS                   = {
    "winged_rat"            : (10, 20, 30, 1.0, 20, 5, 30, 0, 1, 0.0),
    "lizard"                : (40, 50, 60, 300.0, 60, 40, 25, 0, 0, 0.0),
    "halfling"              : (80, 10, 150, 45.0, 110, 20, 26, 0, 0, 0.0),
    "human"                 : (60, 30, 170, 80.0, 175, 60, 37, 1, 0, 4900.0),
    "orc"                   : (120, 70, 90, 150.0, 200, 120, 38, 0, 0, 0.0),
}

def make_rows(per_class: int = 4) -> pd.DataFrame:
    """A small, valid raw table: per_class rows of each raw class."""
    rows                    = []
    for raw, values in FAKE_ROWS.items():
        for _ in range(per_class):
            rows.append([raw, *values])
    return pd.DataFrame(rows, columns=list(schema.RAW_COLUMNS))

@pytest.fixture
def raw_rows() -> pd.DataFrame:
    """A fresh valid raw table for each test, safe to edit."""
    return make_rows()

@pytest.fixture
def write_csv(tmp_path):
    """Return a function that saves a raw table as a CSV file."""
    def _write(table: pd.DataFrame, name: str = "fake.csv") -> Path:
        path                = tmp_path / name
        table.to_csv(path, index=False)
        return path
    return _write

@pytest.fixture
def write_images(tmp_path):
    """
    Return a function that saves fake PNGs in class folders.

    names: file paths like "orc/orc_A001.png". Each image gets
    different pixels (from its position), so no two are duplicates.
    """
    def _write(names, shape=config.IMAGE_SHAPE) -> Path:
        root                = tmp_path / "images"
        for i, name in enumerate(names):
            path            = root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            image           = np.full(shape, i % 256, dtype=np.uint8)
            image.flat[0]   = i // 256
            iio.imwrite(path, image)
        return root
    return _write

@pytest.fixture(scope="session")
def real_telemetry():
    if not config.TELEMETRY_CSV.is_file():
        pytest.skip("real telemetry CSV not present")
    return schema.load_telemetry()

@pytest.fixture(scope="session")
def real_index():
    if not config.IMAGE_DIR.is_dir():
        pytest.skip("real image folder not present")
    return schema.build_image_index()
