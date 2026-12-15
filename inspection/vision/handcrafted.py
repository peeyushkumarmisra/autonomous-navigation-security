# =====================================================================
# inspection/vision/handcrafted.py: hand-made image features
# =====================================================================
# BIG PICTURE
#   The image channel asks two questions (D20). "Is this the unit I
#   am standing at?" needs colour, because colour identifies the
#   design. "What type of machine is this?" needs shape, because
#   shape carries over to machines never seen before. This file turns
#   pixels into those two sets of numbers, plus the grey crops the
#   neural encoder learns from.
#
# WHAT IT DOES
#   load_images()       paths -> pixels, through the Step 1 gate.
#   foreground()        which pixels belong to the machine.
#   colour_histogram()  192 numbers: HSV colours of the machine.
#   hog_features()      1,764 numbers: edge directions (HOG).
#   grey_crops()        the machine cut out, squared, grey, 64 x 64.
#
# WHAT IT DOES NOT DO
#   Nothing is fitted here (no scaler, no PCA): these functions look
#   at one image at a time, so they cannot leak between splits.
#
# PROGRAMMING STYLES
#   Functional core: pure functions, pixels in, numbers out.
#   Design by contract: every function checks it got a stack of
#     80 x 80 RGB uint8 images.
# =====================================================================

from pathlib import Path
from typing import Sequence

import cv2
import numpy as np
from skimage.feature import hog

from core import config, schema
from inspection.settings import FEATURES, FeatureConfig


def _check(images: np.ndarray) -> np.ndarray:
    if images.ndim != 4 or images.shape[1:] != config.IMAGE_SHAPE:
        raise ValueError(f"expected N x {config.IMAGE_SHAPE} images, "
                         f"got {images.shape}")
    if images.dtype != np.uint8:
        raise ValueError("images must be uint8 (0-255)")
    return images


def load_images(paths: Sequence[str],
                root: Path = config.IMAGE_DIR) -> np.ndarray:
    """Read images by their index path, e.g. "orc/orc_D090.png"."""
    if not paths:
        raise ValueError("no paths given")
    return np.stack([schema.read_image(root / p) for p in paths])


def foreground(images: np.ndarray,
               cfg: FeatureConfig = FEATURES) -> np.ndarray:
    """True where a pixel is brighter than near-black."""
    return _check(images).max(axis=-1) > cfg.foreground_cutoff


def colour_histogram(images: np.ndarray,
                     cfg: FeatureConfig = FEATURES) -> np.ndarray:
    """HSV histogram of the machine's pixels, one row per image.

    Divided by the machine's size, so a small and a large machine of
    the same colours give the same numbers.
    """
    masks = foreground(images, cfg)
    bins = cfg.colour_bins
    out = np.zeros((len(images), int(np.prod(bins))))
    for i, image in enumerate(images):
        hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
        counts, _ = np.histogramdd(
            hsv[masks[i]], bins=bins,
            range=((0, 180), (0, 256), (0, 256)),
        )
        out[i] = counts.ravel() / max(1, masks[i].sum())
    return out


def hog_features(images: np.ndarray,
                 cfg: FeatureConfig = FEATURES) -> np.ndarray:
    """Edge directions in small cells of the grey image."""
    _check(images)
    return np.stack([
        hog(cv2.cvtColor(image, cv2.COLOR_RGB2GRAY),
            orientations=cfg.hog_orientations,
            pixels_per_cell=(cfg.hog_cell, cfg.hog_cell),
            cells_per_block=(cfg.hog_block, cfg.hog_block))
        for image in images
    ])


def grey_crops(images: np.ndarray, size: int,
               cfg: FeatureConfig = FEATURES) -> np.ndarray:
    """Cut out the machine, pad to a square, shrink, scale to 0-1.

    Cropping removes "where in the frame" and greying removes hue,
    so the encoder has to learn from shape.
    """
    masks = foreground(images, cfg)
    out = np.zeros((len(images), size, size), dtype=np.float32)
    for i, image in enumerate(images):
        grey = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        rows = np.flatnonzero(masks[i].any(axis=1))
        cols = np.flatnonzero(masks[i].any(axis=0))
        if len(rows):
            grey = grey[rows[0]:rows[-1] + 1, cols[0]:cols[-1] + 1]
        side = max(grey.shape)
        square = np.zeros((side, side), dtype=np.uint8)
        top = (side - grey.shape[0]) // 2
        left = (side - grey.shape[1]) // 2
        square[top:top + grey.shape[0],
               left:left + grey.shape[1]] = grey
        out[i] = cv2.resize(square, (size, size),
                            interpolation=cv2.INTER_AREA) / 255.0
    return out
