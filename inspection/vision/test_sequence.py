# =====================================================================
# inspection/vision/test_sequence.py: the replay check
# =====================================================================
# BIG PICTURE
#   A looped feed is invisible frame by frame; only the sequence
#   shows it. These tests prove an exact repeat gets the highest
#   possible score, that streams are never compared with each other,
#   and that a frame with nothing before it is not judged.
#
# WHAT IT DOES
#   Hand-made sequences of distinct and repeated frames.
#
# WHAT IT DOES NOT DO
#   No alarm line (that is set from clean validation data in A8).
#
# PROGRAMMING STYLES
#   Negative space: first frames are NaN, never pass or fail.
# =====================================================================

import numpy as np
import pytest

from inspection.vision.sequence import replay_scores, small


def frames(n: int) -> np.ndarray:
    out = np.zeros((n, 80, 80, 3), dtype=np.uint8)
    for i in range(n):
        out[i, 10 + 5 * i:30 + 5 * i, 20:40] = 200
    return out


def test_small_is_scaled_to_one():
    flat = small(frames(2))
    assert flat.shape == (2, 32 * 32 * 3)
    assert 0 <= flat.min() and flat.max() <= 1


def test_exact_repeat_scores_highest():
    seq = frames(4)
    seq[3] = seq[1]
    scores = replay_scores(seq, [0, 0, 0, 0], window=3)
    assert np.isnan(scores[0])
    assert scores[3] == 0.0
    assert scores[1] < 0 and scores[2] < 0


def test_streams_are_not_compared():
    seq = frames(2)
    seq[1] = seq[0]
    scores = replay_scores(seq, [0, 1], window=3)
    assert np.isnan(scores).all()


def test_window_limits_how_far_back():
    seq = frames(5)
    seq[4] = seq[0]
    assert replay_scores(seq, [0] * 5, window=2)[4] < 0
    assert replay_scores(seq, [0] * 5, window=4)[4] == 0.0


def test_bad_inputs_refused():
    with pytest.raises(ValueError):
        replay_scores(frames(2), [0, 0], window=0)
    with pytest.raises(ValueError):
        replay_scores(frames(2), [0], window=1)
        
