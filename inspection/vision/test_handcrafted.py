# =====================================================================
# inspection/vision/test_handcrafted.py: hand-made image features
# =====================================================================
# BIG PICTURE
#   Every image detector stands on these numbers. These tests check
#   them on images whose right answer is obvious: one red square on
#   black, a tiny machine, an image of the wrong shape.
#
# WHAT IT DOES
#   Sizes of each feature, the foreground rule, a colour histogram
#   that counts only the machine, grey crops that centre and fill,
#   and refusal of images that are not 80 x 80 RGB uint8.
#
# WHAT IT DOES NOT DO
#   No fitting and no real data.
#
# PROGRAMMING STYLES
#   Functional core: pure functions, hand-checked answers.
#   Design by contract: a wrong image shape must be refused.
# =====================================================================

import numpy as np
import pytest

from inspection.vision import handcrafted as hc


def red_square(side: int = 20, at: int = 10) -> np.ndarray:
    image = np.zeros((1, 80, 80, 3), dtype=np.uint8)
    image[0, at:at + side, at:at + side] = (255, 0, 0)
    return image


def test_feature_sizes():
    images = np.concatenate([red_square(), red_square(10, 50)])
    assert hc.colour_histogram(images).shape == (2, 192)
    assert hc.hog_features(images).shape == (2, 1764)
    assert hc.grey_crops(images, 64).shape == (2, 64, 64)


def test_foreground_ignores_near_black():
    image = red_square()
    image[0, 0, 0] = (5, 5, 5)
    mask = hc.foreground(image)
    assert mask.sum() == 400
    assert not mask[0, 0, 0]


def test_colour_histogram_counts_only_the_machine():
    histogram = hc.colour_histogram(red_square())[0]
    # All 400 machine pixels are pure red: one bin holds everything.
    assert histogram.sum() == pytest.approx(1.0)
    assert histogram.max() == pytest.approx(1.0)


def test_same_colours_any_size_same_histogram():
    big = hc.colour_histogram(red_square(30))[0]
    small = hc.colour_histogram(red_square(6))[0]
    assert np.allclose(big, small)


def test_grey_crop_fills_the_frame():
    crop = hc.grey_crops(red_square(10, 60), 32)[0]
    assert crop.min() >= 0 and crop.max() <= 1
    # The machine was cut out and scaled up: it fills the crop.
    assert (crop > 0).mean() > 0.9


def test_empty_image_gives_black_crop():
    empty = np.zeros((1, 80, 80, 3), dtype=np.uint8)
    assert hc.grey_crops(empty, 16).max() == 0


@pytest.mark.parametrize("bad", [
    np.zeros((1, 64, 64, 3), dtype=np.uint8),
    np.zeros((1, 80, 80, 3), dtype=np.float32),
])
def test_wrong_images_are_refused(bad):
    with pytest.raises(ValueError):
        hc.colour_histogram(bad)


def test_load_images_reads_index_paths(fake_image_root):
    images = hc.load_images(["orc/orc_A001.png", "human/human_B002.png"],
                            fake_image_root)
    assert images.shape == (2, 80, 80, 3)
