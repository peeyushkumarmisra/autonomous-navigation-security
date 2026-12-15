# =====================================================================
# inspection/vision/test_ids.py: the Image Watchman
# =====================================================================
# BIG PICTURE
#   The Image Watchman is what A8 and the Verdict call. These tests
#   check it on the fake set: one score per detector per frame, an
#   alarm line for each, a swapped unit flagged by the unit check,
#   and a saved watchman that only loads for its own split.
#
# WHAT IT DOES
#   Loads the watchman fitted by the fake_models fixture and checks
#   score(), flags(), load() and the split guard.
#
# WHAT IT DOES NOT DO
#   No attacks (A7) and no grading (A8).
#
# PROGRAMMING STYLES
#   Design by contract: flags() before set_alarms() must raise.
# =====================================================================

import pytest

from core import schema, splits
from inspection.vision import handcrafted as hc
from inspection.vision.ids import Detector, VisionIDS


@pytest.fixture(scope="module")
def watchman(fake_models, fake_image_root, tiny):
    records = schema.build_image_index(fake_image_root)
    split = splits.split_images(records, 42, tiny.split)
    ids = VisionIDS.load(fake_models.folder, splits.fingerprint(split))
    by_path = {r.path: r for r in records}
    return ids, split, by_path


def test_one_score_per_detector(watchman, fake_image_root):
    ids, split, by_path = watchman
    paths = list(split.test[:6])
    scores = ids.score(hc.load_images(paths, fake_image_root),
                       [str(by_path[p].unit) for p in paths],
                       [by_path[p].asset_class.value for p in paths])
    assert list(scores.columns) == [d.value for d in Detector]
    assert len(scores) == 6
    assert set(ids.flags(scores).columns) == set(scores.columns)


def test_swapped_unit_is_flagged(watchman, fake_image_root):
    ids, split, by_path = watchman
    path = next(p for p in split.test
                if str(by_path[p].unit) in ids.unit_check.known_units)
    unit = str(by_path[path].unit)
    other = next(u for u in ids.unit_check.known_units if u != unit)
    image = hc.load_images([path], fake_image_root)
    cls = [by_path[path].asset_class.value]
    honest = ids.flags(ids.score(image, [unit], cls))
    lying = ids.flags(ids.score(image, [other], cls))
    assert not honest["unit_colour"].iloc[0]
    assert lying["unit_colour"].iloc[0]


def test_flags_need_alarms_first(watchman):
    ids, _, _ = watchman
    bare = VisionIDS(ids.features, ids.unit_check, ids.type_checks,
                     ids.dec)
    with pytest.raises(RuntimeError, match="set_alarms"):
        bare.flags(None)


def test_load_refuses_other_split(fake_models):
    with pytest.raises(RuntimeError, match="another split"):
        VisionIDS.load(fake_models.folder, "not-this-split")
