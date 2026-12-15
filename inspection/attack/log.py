# =====================================================================
# inspection/attack/log.py: the Scribe (every tamper, written down)
# =====================================================================
# BIG PICTURE
#   Detectors are graded by comparing what they flagged with what the
#   Trickster actually did. That ground truth lives here. If one
#   tamper went unlogged, a caught attack would count as a false
#   alarm and every score would be wrong. So the log is checked
#   against the data, both ways.
#
# WHAT IT DOES
#   - TamperRecord: one changed item (a reading or an image): which
#     stream, which position, which attack, which target, how strong.
#   - check_logged(): every changed position has a record, and every
#     record points at a changed position.
#   - to_table() / save(): the log as a table and a CSV in RESULTS/.
#
# WHAT IT DOES NOT DO
#   It never attacks anything and never decides what was caught.
#
# PROGRAMMING STYLES
#   Type-driven design: Channel and TamperRecord are frozen types.
#   Negative space: check_logged() makes "a tamper without a log
#     entry" impossible to miss.
# =====================================================================

from dataclasses import asdict, dataclass
from enum import StrEnum
from pathlib import Path

import pandas as pd


class Channel(StrEnum):
    TELEMETRY = "telemetry"
    CAMERA = "camera"


class TamperLogError(AssertionError):
    """The log and the data disagree about what was tampered."""


@dataclass(frozen=True)
class TamperRecord:
    """One tampered item.

    item: the row_id or image path that was SUPPOSED to be there.
    target: the sensor hit, or "" when the whole item was hit.
    """

    channel: Channel
    round: int
    stream: int
    position: int
    item: str
    attack: str
    target: str
    strength: float


def check_logged(
    changed: set[tuple[int, int]],
    records: tuple[TamperRecord, ...],
) -> None:
    """changed: (stream, position) pairs that differ from clean."""
    logged = {(r.stream, r.position) for r in records}
    if len(logged) != len(records):
        raise TamperLogError("one position was logged twice")
    unlogged = changed - logged
    if unlogged:
        raise TamperLogError(f"tampered but not logged: "
                             f"{sorted(unlogged)[:5]}")
    phantom = logged - changed
    if phantom:
        raise TamperLogError(f"logged but not tampered: "
                             f"{sorted(phantom)[:5]}")


def to_table(records: tuple[TamperRecord, ...]) -> pd.DataFrame:
    columns = list(TamperRecord.__dataclass_fields__)
    return pd.DataFrame([asdict(r) for r in records], columns=columns)


def save(records: tuple[TamperRecord, ...], path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    to_table(records).to_csv(path, index=False)
    return path
