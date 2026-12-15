# =====================================================================
# inspection/test_verdict.py: the A -> C contract
# =====================================================================
# BIG PICTURE
#   Group C will trust the Verdict without second-guessing it, so
#   its rules are tested here: a reason is always given for
#   SUSPICIOUS, each kind of evidence produces its own reason, and a
#   clean visit is TRUSTED.
#
# WHAT IT DOES
#   - Verdict refuses SUSPICIOUS without a reason and TRUSTED with
#     one.
#   - Inspector.inspect with stand-in watchmen (simple fakes), so
#     each rule is tested on its own: bucket, wrong machine type,
#     camera alarm, clean.
#
# WHAT IT DOES NOT DO
#   No real models: the real Verdict demo is RESULTS/
#   a8_verdict_demo.md.
#
# PROGRAMMING STYLES
#   Negative space: the impossible Verdicts must not be buildable.
# =====================================================================

import numpy as np
import pandas as pd
import pytest

from inspection.telemetry.reject import SUSPICIOUS, Decisions
from inspection.verdict import Inspector, Status, Verdict
from inspection.vision.outlier import Alarm


class FakeTelemetry:
    def __init__(self, labels):
        self.labels = np.array(labels, dtype=object)

    def screen(self, table):
        confidence = np.where(self.labels == SUSPICIOUS, 0.1, 0.99)
        return Decisions(self.labels, self.labels, confidence, 0.5)


class FakeVision:
    def __init__(self, flagged: bool):
        self.flagged = flagged

    def score(self, frames, units, classes):
        return pd.DataFrame({"unit_colour": np.zeros(len(frames))})

    def flags(self, scores):
        return pd.DataFrame({"unit_colour": [self.flagged]
                             + [False] * (len(scores) - 1)})


def frames(n: int = 3) -> np.ndarray:
    out = np.zeros((n, 80, 80, 3), dtype=np.uint8)
    for i in range(n):
        out[i, 10 + 10 * i:20 + 10 * i, 30:40] = 150
    return out


def inspector(labels, flagged=False) -> Inspector:
    return Inspector(FakeTelemetry(labels), FakeVision(flagged),
                     Alarm("replay", 0.0), window=2)


def test_verdict_needs_reason_exactly_when_suspicious():
    with pytest.raises(AssertionError):
        Verdict("PLC-A", "plc", Status.SUSPICIOUS, (), 0.0, 0.0)
    with pytest.raises(AssertionError):
        Verdict("PLC-A", "plc", Status.TRUSTED, ("x",), 0.0, 0.0)


def test_clean_visit_is_trusted():
    verdict = inspector(["plc", "plc"]).inspect(
        "PLC-A", "plc", pd.DataFrame(index=[0, 1]), frames())
    assert verdict.status is Status.TRUSTED


def test_bucket_gives_a_telemetry_reason():
    verdict = inspector(["plc", SUSPICIOUS]).inspect(
        "PLC-A", "plc", pd.DataFrame(index=[0, 1]), frames())
    assert verdict.status is Status.SUSPICIOUS
    assert "1 of 2 readings" in verdict.reasons[0]


def test_wrong_machine_type_gives_a_reason():
    verdict = inspector(["plc", "drone"]).inspect(
        "PLC-A", "plc", pd.DataFrame(index=[0, 1]), frames())
    assert any("registry says plc" in r for r in verdict.reasons)


def test_camera_alarm_gives_a_reason():
    verdict = inspector(["plc"], flagged=True).inspect(
        "PLC-A", "plc", pd.DataFrame(index=[0]), frames())
    assert verdict.reasons == ("camera: unit_colour flagged 1 of 3",)
    assert verdict.frames_flagged == pytest.approx(1 / 3)
