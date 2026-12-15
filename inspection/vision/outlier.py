# =====================================================================
# inspection/vision/outlier.py: where the alarm line goes (A6)
# =====================================================================
# BIG PICTURE
#   A score says "how strange"; an alarm needs a line. Every image
#   detector draws its line the same way the telemetry bucket did
#   (Step 4): from CLEAN validation images only, so that at most 1%
#   of them would raise an alarm. Attacks never set the line,
#   because a real system never sees them in advance.
#
# WHAT IT DOES
#   fit_threshold()  the line, from clean validation scores.
#   Alarm            a named line: flags() says which scores cross
#                    it; checked() says which images could be judged
#                    at all (a NaN score means no baseline).
#
# WHAT IT DOES NOT DO
#   It never computes a score (clusters.py, dec.py, sequence.py do).
#
# PROGRAMMING STYLES
#   Functional core: pure functions and a frozen value type.
#   Negative space: a NaN score never raises an alarm and never
#     counts as passed; it is reported as unchecked.
# =====================================================================

from dataclasses import dataclass

import numpy as np


def fit_threshold(clean_scores: np.ndarray, false_alarm: float) -> float:
    """Higher score = stranger. Flag if score > threshold.

    The threshold is the k-th highest clean score, k = floor(budget
    x images), so at most k clean validation images are above it.
    """
    if not 0.0 < false_alarm < 1.0:
        raise ValueError("false_alarm must be in (0, 1)")
    scores = np.asarray(clean_scores, dtype=float)
    scores = np.sort(scores[np.isfinite(scores)])[::-1]
    if len(scores) == 0:
        raise ValueError("no clean scores to set a threshold from")
    return float(scores[int(np.floor(false_alarm * len(scores)))])


@dataclass(frozen=True)
class Alarm:
    name: str
    threshold: float

    def checked(self, scores: np.ndarray) -> np.ndarray:
        return np.isfinite(np.asarray(scores, dtype=float))

    def flags(self, scores: np.ndarray) -> np.ndarray:
        scores = np.asarray(scores, dtype=float)
        # NaN > threshold is already False; checked() states the
        # rule out loud instead of leaning on that quirk.
        return self.checked(scores) & (scores > self.threshold)
