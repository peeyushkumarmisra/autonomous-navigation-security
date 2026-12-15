# =====================================================================
# inspection/vision/sequence.py: the replay check (A7)
# =====================================================================
# BIG PICTURE
#   A single-frame detector cannot see a looped feed: every replayed
#   frame is a perfectly normal, clean image. Only the SEQUENCE gives
#   it away: the same picture arrives again. This check compares each
#   frame with the few frames before it in the same visit.
#   Step 0 found 239 honest next-frame pairs that are almost
#   identical, so "almost identical" alone would raise false alarms.
#   The line is therefore set from clean validation visits, with the
#   same 1% budget as every other detector.
#
# WHAT IT DOES
#   small()          32 x 32 copies scaled to 0-1 (fast distances).
#   replay_scores()  minus the smallest distance to the previous
#                    `window` frames of the same stream; higher =
#                    stranger. The first frame of a stream is NaN.
#
# WHAT IT DOES NOT DO
#   No alarm line here: outlier.fit_threshold() draws it in A8.
#
# PROGRAMMING STYLES
#   Functional core: pure functions of the frames and their order.
#   Negative space: a frame with nothing before it is never scored
#     (NaN), so it can neither pass nor fail.
# =====================================================================

import cv2
import numpy as np


def small(images: np.ndarray) -> np.ndarray:
    """N x (32 * 32 * 3) floats in 0-1, as in the EDA (Part B)."""
    return np.stack([
        cv2.resize(image, (32, 32), interpolation=cv2.INTER_AREA)
        for image in images
    ]).reshape(len(images), -1).astype(np.float32) / 255.0


def replay_scores(images: np.ndarray, stream_of,
                  window: int) -> np.ndarray:
    """Frames must be in stream order. Distance = RMS pixel gap."""
    if window < 1:
        raise ValueError("window must be 1 or more")
    stream_of = np.asarray(stream_of)
    if len(stream_of) != len(images):
        raise ValueError("one stream id per frame is required")
    flat = small(images)
    out = np.full(len(images), np.nan)
    for i in range(len(images)):
        earlier = [j for j in range(max(0, i - window), i)
                   if stream_of[j] == stream_of[i]]
        if earlier:
            gaps = np.sqrt(((flat[earlier] - flat[i]) ** 2).mean(1))
            out[i] = -gaps.min()
    return out
