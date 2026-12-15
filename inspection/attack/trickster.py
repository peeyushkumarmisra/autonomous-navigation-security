# =====================================================================
# inspection/attack/trickster.py: the Trickster (when and where)
# =====================================================================
# BIG PICTURE
#   A real attacker does not tamper with every reading. It picks a
#   moment, a target and a method, and the defender never sees it
#   coming. The Trickster does the same, at random but seeded, so
#   any run can be replayed exactly and graded against its log.
#
# WHAT IT DOES
#   - make_streams(): groups TEST readings into asset visits of
#     equal length, one sub-class per visit.
#   - plan_episodes(): for each stream, decides whether to attack,
#     with what, on which target, how hard, where and for how long.
#     Works for any channel: the camera Trickster (A7) reuses it.
#   - tamper_telemetry(): applies the planned telemetry attacks and
#     writes a TamperRecord for every reading it changed.
#
# WHAT IT DOES NOT DO
#   - It never sees training or validation rows: the caller passes
#     test rows only, and the A4 shell checks that.
#   - It knows nothing about the detectors.
#
# PROGRAMMING STYLES
#   Functional core: every function is pure; the seed and round
#     number fix every random draw.
#   Negative space: tamper_telemetry() calls check_logged(), so a
#     changed reading without a log entry stops the run.
#   Type-driven design: Episode and TamperedStreams are frozen.
# =====================================================================

from dataclasses import dataclass
from typing import Sequence

import numpy as np
import pandas as pd

from core import config
from core.schema import SENSORS
from inspection.attack.log import Channel, TamperRecord, check_logged
from inspection.attack.telemetry import ATTACKS


@dataclass(frozen=True)
class Episode:
    """One attack inside one stream, from start for length items."""

    round: int
    stream: int
    start: int
    length: int
    attack: str
    target: str
    strength: float


@dataclass(frozen=True)
class TamperedStreams:
    """Readings in stream order, tampered, plus the truth.

    table columns: round, stream, position, row_id, sub_class, the
    7 SENSORS, attack ("" if clean), strength, episode (-1 if clean).
    """

    table: pd.DataFrame
    records: tuple[TamperRecord, ...]


def make_streams(
    table: pd.DataFrame, length: int, seed: int = config.SEED,
) -> tuple[tuple[int, ...], ...]:
    """Cut rows into visits of `length` readings of one sub-class.

    Rows left over at the end of a sub-class (fewer than `length`)
    are not used, so every stream has the same length.
    """
    rng = np.random.default_rng(seed)
    streams = []
    for sub_class in sorted(table["sub_class"].unique()):
        rows = table.loc[table["sub_class"] == sub_class, "row_id"]
        ids = np.sort(rows.to_numpy())
        rng.shuffle(ids)
        for start in range(0, len(ids) - length + 1, length):
            streams.append(tuple(int(i) for i in ids[start:start
                                                     + length]))
    return tuple(streams)


def plan_episodes(
    stream_lengths: Sequence[int],
    strengths: dict[str, tuple[float, ...]],
    targets: Sequence[str],
    share: float,
    episode_min: int,
    episode_max: int,
    round_: int,
    seed: int = config.SEED,
) -> tuple[Episode, ...]:
    """At most one episode per stream, drawn at random."""
    # One generator per (seed, round): round 3 is the same on every
    # machine, and changing round 3 does not change round 4.
    rng = np.random.default_rng([seed, round_])
    attacks = list(strengths)
    episodes = []
    for stream, n in enumerate(stream_lengths):
        if rng.random() >= share or n < episode_min:
            continue
        attack = attacks[rng.integers(len(attacks))]
        levels = strengths[attack]
        longest = min(episode_max, n)
        length = int(rng.integers(episode_min, longest + 1))
        episodes.append(Episode(
            round=round_,
            stream=stream,
            start=int(rng.integers(0, n - length + 1)),
            length=length,
            attack=attack,
            target=str(targets[rng.integers(len(targets))]),
            strength=float(levels[rng.integers(len(levels))]),
        ))
    return tuple(episodes)


def _changed(clean: np.ndarray, dirty: np.ndarray) -> np.ndarray:
    """Rows where any value differs. NaN vs number counts as a
    change; NaN vs NaN does not."""
    same = (clean == dirty) | (np.isnan(clean) & np.isnan(dirty))
    return ~same.all(axis=1)


def tamper_telemetry(
    table: pd.DataFrame,
    streams: tuple[tuple[int, ...], ...],
    episodes: tuple[Episode, ...],
    scale: np.ndarray,
    round_: int,
    seed: int = config.SEED,
) -> TamperedStreams:
    """Apply the planned attacks to the streams of one round."""
    rng = np.random.default_rng([seed, round_, 1])
    by_id = table.set_index("row_id")
    ids = [i for stream in streams for i in stream]
    clean = by_id.loc[ids, list(SENSORS)].to_numpy(dtype=float)
    dirty = clean.copy()
    offsets = np.cumsum([0] + [len(s) for s in streams])
    attack = np.full(len(ids), "", dtype=object)
    strength = np.zeros(len(ids))
    episode_of = np.full(len(ids), -1)

    for number, ep in enumerate(episodes):
        if ep.round != round_:
            raise ValueError("episode belongs to another round")
        first = offsets[ep.stream] + ep.start
        rows = slice(first, first + ep.length)
        target = SENSORS.index(ep.target)
        dirty[rows] = ATTACKS[ep.attack](
            dirty[rows], scale, ep.strength, target, rng,
        )
        attack[rows], strength[rows] = ep.attack, ep.strength
        episode_of[rows] = number

    # Only rows that really changed count as tampered. A freeze on
    # the episode's first reading, for example, changes nothing.
    changed = _changed(clean, dirty)
    attack[~changed], strength[~changed] = "", 0.0
    episode_of[~changed] = -1

    stream_of = np.repeat(np.arange(len(streams)),
                          [len(s) for s in streams])
    position = np.arange(len(ids)) - offsets[stream_of]
    out = pd.DataFrame(dirty, columns=list(SENSORS))
    out.insert(0, "round", round_)
    out.insert(1, "stream", stream_of)
    out.insert(2, "position", position)
    out.insert(3, "row_id", ids)
    out.insert(4, "sub_class", by_id.loc[ids, "sub_class"].to_numpy())
    out["attack"], out["strength"] = attack, strength
    out["episode"] = episode_of

    by_number = dict(enumerate(episodes))
    records = tuple(
        TamperRecord(
            channel=Channel.TELEMETRY, round=round_,
            stream=int(stream_of[i]), position=int(position[i]),
            item=str(ids[i]), attack=str(attack[i]),
            target=(by_number[episode_of[i]].target
                    if attack[i] != "noise" else ""),
            strength=float(strength[i]),
        )
        for i in np.flatnonzero(changed)
    )
    check_logged(
        {(int(stream_of[i]), int(position[i]))
         for i in np.flatnonzero(_changed(clean, out[list(SENSORS)]
                                          .to_numpy()))},
        records,
    )
    return TamperedStreams(out, records)


# ---------------------------------------------------------------------
# Imperative shell: one round on the real test rows, for a look
# ---------------------------------------------------------------------
def main() -> None:
    from core import schema, splits
    from inspection.attack import log
    from inspection.attack.telemetry import sensor_scale
    from inspection.settings import TELEMETRY_ATTACKS as cfg

    telemetry = schema.load_telemetry()
    split = splits.split_telemetry(telemetry.table)
    table = telemetry.table.set_index("row_id")
    test = table.loc[list(split.test)].reset_index()
    train = table.loc[list(split.train)]
    streams = make_streams(test, cfg.stream_length)
    episodes = plan_episodes(
        [len(s) for s in streams], cfg.strengths, SENSORS,
        cfg.attack_share, cfg.episode_min, cfg.episode_max, round_=0,
    )
    result = tamper_telemetry(test, streams, episodes,
                              sensor_scale(train), round_=0)
    path = log.save(result.records,
                    config.RESULTS_DIR / "a3_tamper_log.csv")
    print("streams:", len(streams), "episodes:", len(episodes),
          "tampered readings:", len(result.records))
    print(log.to_table(result.records)["attack"].value_counts()
          .to_string())
    print("log saved:", path)


if __name__ == "__main__":
    main()
