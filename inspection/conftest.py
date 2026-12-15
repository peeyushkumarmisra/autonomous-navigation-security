# =====================================================================
# inspection/conftest.py: fake images and tiny settings
# =====================================================================
# BIG PICTURE
#   The image steps (A5 to A8) train networks and read thousands of
#   images, which takes minutes. Their tests instead use a small fake
#   image set with the same folder layout and file names as DATA/,
#   and tiny settings, so the whole image pipeline runs in seconds
#   and does not need DATA/ at all.
#
# WHAT IT DOES
#   - fake_image_root: 5 classes x 3 units (30, 30 and 12 frames).
#     Each class has its own shape, each unit its own colour, each
#     frame its own position, so no two images are identical.
#   - tiny: split, encoder, DEC and camera settings scaled down to
#     fit the fake set (tiny.split, tiny.encoder, tiny.dec,
#     tiny.camera).
#   - fake_models: the A5 and A6 shells run once on the fake set,
#     shared by the A6 to A8 tests.
#
# WHAT IT DOES NOT DO
#   It never touches DATA/, MODELS/ or RESULTS/.
#
# PROGRAMMING STYLES
#   Functional core: draw() is a pure function of class, unit and
#     frame, so the fake set is the same on every run.
# =====================================================================

from types import SimpleNamespace

import cv2
import imageio.v3 as iio
import numpy as np
import pytest

from core.config import SplitConfig
from inspection.settings import (
    CameraAttackConfig,
    DecConfig,
    EncoderConfig,
)

RAW_CLASSES = ("halfling", "human", "lizard", "orc", "wingedrat")
UNIT_FRAMES = {"A": 30, "B": 30, "C": 12}
UNIT_COLOURS = {"A": (230, 60, 40), "B": (40, 200, 90),
                "C": (60, 90, 240)}

SMALL_SPLIT = SplitConfig(min_holdout_frames=20, min_block_frames=10)
TINY_ENCODER = EncoderConfig(crop_size=32, latent=16, head=16,
                             epochs=2, batch=32)
TINY_DEC = DecConfig(epochs=1, batch=64)
TINY_CAMERA = CameraAttackConfig(rounds=2, episode_max=2)


def draw(raw_class: str, letter: str, frame: int) -> np.ndarray:
    """One fake 80 x 80 frame: class = shape, unit = colour."""
    image = np.zeros((80, 80, 3), dtype=np.uint8)
    shift = RAW_CLASSES.index(raw_class) * 3
    colour = tuple(int((c + 17 * shift) % 256)
                   for c in UNIT_COLOURS[letter])
    x, y = 25 + frame % 6 * 3, 25 + frame // 6 * 3
    if raw_class == "halfling":
        cv2.rectangle(image, (x, y), (x + 20, y + 20), colour, -1)
    elif raw_class == "human":
        cv2.circle(image, (x + 10, y + 10), 12, colour, -1)
    elif raw_class == "lizard":
        points = np.array([[x, y + 22], [x + 11, y], [x + 22, y + 22]])
        cv2.fillPoly(image, [points], colour)
    elif raw_class == "orc":
        cv2.rectangle(image, (x, y + 7), (x + 24, y + 14), colour, -1)
        cv2.rectangle(image, (x + 8, y), (x + 15, y + 22), colour, -1)
    else:
        cv2.ellipse(image, (x + 12, y + 8), (14, 6), 0, 0, 360,
                    colour, -1)
    return image


@pytest.fixture(scope="session")
def fake_image_root(tmp_path_factory):
    root = tmp_path_factory.mktemp("fake_images")
    for raw_class in RAW_CLASSES:
        folder = root / raw_class
        folder.mkdir()
        for letter, frames in UNIT_FRAMES.items():
            for frame in range(1, frames + 1):
                iio.imwrite(folder / f"{raw_class}_{letter}{frame:03d}"
                            ".png", draw(raw_class, letter, frame))
    return root


@pytest.fixture(scope="session")
def tiny() -> SimpleNamespace:
    """Settings scaled down for the fake image set."""
    return SimpleNamespace(split=SMALL_SPLIT, encoder=TINY_ENCODER,
                           dec=TINY_DEC, camera=TINY_CAMERA)


@pytest.fixture(scope="session")
def fake_models(fake_image_root, tiny, tmp_path_factory):
    """A5 and A6 run once on the fake set; A6 to A8 tests reuse them.

    Imports are inside, so this file loads even before A6 exists.
    """
    from inspection.vision import fit_detectors, fit_features

    folder = tmp_path_factory.mktemp("vision")
    a5 = fit_features.run(root=fake_image_root, split_cfg=tiny.split,
                          encoder_cfg=tiny.encoder, out=folder,
                          report=folder / "a5")
    a6 = fit_detectors.run(root=fake_image_root, split_cfg=tiny.split,
                           dec_cfg=tiny.dec, folder=folder,
                           report=folder / "a6")
    return SimpleNamespace(folder=folder, a5=a5, a6=a6)
