# =====================================================================
# inspection/vision/test_features.py: feature spaces and the bar
# =====================================================================
# BIG PICTURE
#   The bar decides which feature the project trusts, so the grading
#   must be right, and the fitted spaces must stay tied to the split
#   they were fitted on.
#
# WHAT IT DOES
#   - bar_grades: perfectly separated points pass; random points
#     fail.
#   - FittedFeatures on the fake image set: one space per kind with
#     the planned sizes; save/load round-trips; another split is
#     refused.
#   - matched_accuracy on a hand-made case.
#
# WHAT IT DOES NOT DO
#   No real data and no detectors.
#
# PROGRAMMING STYLES
#   Design by contract: loading with the wrong split id must raise.
# =====================================================================

import numpy as np
import pytest
import torch

from core import schema, splits
from inspection.settings import FEATURES
from inspection.vision import encoder as enc
from inspection.vision import handcrafted as hc
from inspection.vision.features import (
    FittedFeatures,
    Kind,
    bar_grades,
    matched_accuracy,
)


def labelled_points(spread: float, seed: int = 0):
    rng = np.random.default_rng(seed)
    classes = np.repeat(list("abcde"), 40)
    units = np.array([f"{c}{i % 4}" for i, c in enumerate(classes)])
    centres = {c: rng.normal(0, 10, 6) for c in "abcde"}
    points = np.stack([centres[c] for c in classes])
    return points + rng.normal(0, spread, points.shape), classes, units


def test_separated_points_pass_the_bar():
    points, classes, units = labelled_points(0.1)
    grades = bar_grades(points, classes, units, points[::4],
                        classes[::4], seed=0)
    assert grades["ari"] > 0.95 and grades["passes_bar"]


def test_noise_fails_the_bar():
    rng = np.random.default_rng(1)
    _, classes, units = labelled_points(0.1)
    noise = rng.normal(0, 1, (len(classes), 6))
    grades = bar_grades(noise, classes, units, noise[::4],
                        classes[::4], seed=0)
    assert not grades["passes_bar"]


def test_matched_accuracy_by_hand():
    assert matched_accuracy(list("aabb"), [1, 1, 0, 0]) == 1.0
    assert matched_accuracy(list("aabb"), [0, 1, 0, 1]) == 0.5


@pytest.fixture(scope="module")
def fitted(fake_image_root, tiny):
    records = schema.build_image_index(fake_image_root)
    split = splits.split_images(records, 42, tiny.split)
    images = hc.load_images(split.train, fake_image_root)
    model, _ = enc.train_encoder(
        hc.grey_crops(images, tiny.encoder.crop_size), tiny.encoder,
        device=torch.device("cpu"), report=lambda _: None,
    )
    return FittedFeatures.fit(images, model, "split-x", 42), images


def test_one_space_per_kind_with_planned_size(fitted):
    features, images = fitted
    points = features.transform(images[:7])
    assert points[Kind.COLOUR].shape == (7, FEATURES.unit_pca)
    assert points[Kind.HOG].shape == (7, FEATURES.type_pca)
    assert points[Kind.ENCODER].shape == (7, FEATURES.type_pca)


def test_save_load_and_split_guard(fitted, tmp_path):
    features, images = fitted
    features.save(tmp_path)
    back = FittedFeatures.load(tmp_path, "split-x")
    before = features.transform(images[:5])
    after = back.transform(images[:5])
    for kind in Kind:
        assert np.allclose(before[kind], after[kind], atol=1e-4)
    with pytest.raises(RuntimeError, match="another split"):
        FittedFeatures.load(tmp_path, "split-y")
