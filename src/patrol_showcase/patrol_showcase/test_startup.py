"""
test_startup.py
What:  Proves that the saved list of pictures is the same as a fresh one, and that a changed
       picture is noticed. A stale list would let the patrol run on data nobody has checked.
Core:  every test
Shell: folder
"""

import os

import imageio.v3 as iio
import numpy as np
import pytest

from core import config, schema, splits
from patrol_showcase import startup


@pytest.fixture
def folder(tmp_path):
    """Purpose: a tiny dataset, two kinds of machine with two pictures each."""
    rng = np.random.default_rng(0)
    for kind in ("human", "orc"):
        (tmp_path / "images" / kind).mkdir(parents=True)
        for number in range(2):
            pixels = rng.integers(0, 256, config.IMAGE_SHAPE, dtype=np.uint8)
            iio.imwrite(tmp_path / "images" / kind / f"{kind}_A{number:03d}.png", pixels)
    return tmp_path / "images"


def refuse(folder):
    """Purpose: stands in for the slow full read when it must not happen."""
    raise AssertionError("read every picture again")


def test_second_start_reads_no_picture(folder, tmp_path, monkeypatch):
    """Purpose: the full read took nearly five minutes on the laptop, at every start."""
    saved = tmp_path / "RESULTS" / "list.json"
    fresh = startup.read_images(folder, saved)
    assert fresh == schema.build_image_index(folder)
    monkeypatch.setattr(schema, "build_image_index", refuse)
    assert startup.read_images(folder, saved) == fresh


@pytest.mark.parametrize("change", ["new time", "new size", "gone", "new file"])
def test_changed_picture_is_read_again(folder, tmp_path, change):
    """Purpose: an old list would hide a tampered dataset."""
    saved, path = tmp_path / "list.json", folder / "orc" / "orc_A001.png"
    startup.read_images(folder, saved)
    other = np.zeros(config.IMAGE_SHAPE, dtype=np.uint8)
    if change == "new time":
        os.utime(path, ns=(1, 1))
        saved_list = saved.read_text(encoding="utf-8")
        startup.read_images(folder, saved)
        assert saved.read_text(encoding="utf-8") != saved_list
    elif change == "new size":
        iio.imwrite(path, other)
    elif change == "gone":
        path.unlink()
    else:
        iio.imwrite(folder / "orc" / "orc_A002.png", other)
    assert startup.read_images(folder, saved) == schema.build_image_index(folder)


def test_models_of_another_split_are_refused(monkeypatch, tmp_path):
    """Purpose: models judged on their own training pictures would look better than they are."""
    (tmp_path / "replay.json").write_text('{"split_id": "old", "threshold": 1, "window": 8}')
    monkeypatch.setattr(startup, "VISION_DIR", tmp_path)
    monkeypatch.setattr(splits, "split_images", lambda records: records)
    monkeypatch.setattr(splits, "fingerprint", lambda split: "new")
    with pytest.raises(RuntimeError):
        startup.load_inspector(())
