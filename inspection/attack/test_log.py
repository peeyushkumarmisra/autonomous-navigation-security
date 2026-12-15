# =====================================================================
# inspection/attack/test_log.py: tests for the Scribe
# =====================================================================
# BIG PICTURE
#   The tamper log is the answer sheet every detector is graded on.
#   These tests prove it refuses to disagree with the data, in both
#   directions, and that it saves and reads back unchanged.
#
# WHAT IT DOES
#   check_logged(): passes when log and data agree; raises for an
#   unlogged change, a phantom entry and a double entry. save():
#   the CSV round-trips.
#
# WHAT IT DOES NOT DO
#   It runs no attacks; records are made by hand.
#
# PROGRAMMING STYLES
#   Negative space: three of the four tests plant a disagreement and
#     expect TamperLogError.
# =====================================================================

import pandas as pd
import pytest

from inspection.attack import log
from inspection.attack.log import Channel, TamperLogError, TamperRecord


def record(stream: int, position: int) -> TamperRecord:
    return TamperRecord(Channel.TELEMETRY, 0, stream, position,
                        "17", "spike", "noise_db", 4.0)


def test_matching_log_passes():
    log.check_logged({(0, 1), (2, 3)}, (record(0, 1), record(2, 3)))


def test_unlogged_change_fails():
    with pytest.raises(TamperLogError, match="not logged"):
        log.check_logged({(0, 1), (2, 3)}, (record(0, 1),))


def test_phantom_entry_fails():
    with pytest.raises(TamperLogError, match="not tampered"):
        log.check_logged({(0, 1)}, (record(0, 1), record(5, 5)))


def test_double_entry_fails():
    with pytest.raises(TamperLogError, match="twice"):
        log.check_logged({(0, 1)}, (record(0, 1), record(0, 1)))


def test_save_round_trips(tmp_path):
    records = (record(0, 1), record(2, 3))
    path = log.save(records, tmp_path / "sub" / "log.csv")
    back = pd.read_csv(path)
    assert list(back.columns) == list(log.to_table(records).columns)
    assert back["position"].tolist() == [1, 3]
    assert set(back["channel"]) == {"telemetry"}
