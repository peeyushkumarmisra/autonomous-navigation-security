# =====================================================================
# inspection/attack/vision.py: the camera attacks (A7)
# =====================================================================
# BIG PICTURE
#   The Trickster's toolbox for the camera channel. Two families:
#   pixel attacks change what is in a frame (a sticker, sensor noise,
#   something in the way), and feed attacks change WHICH frame is
#   sent (a looped feed, a machine pretending to be another). The
#   planner from trickster.py decides when and where; this file only
#   knows how, and logs every frame it changes.
#
# WHAT IT DOES
#   patch          a square of random colour on the machine,
#                  1, 2, 4 or 8 pixels wide (smallest-patch question)
#   noise          Gaussian noise on every pixel
#   occlusion      part of the machine blacked out
#   replay         the frame before the episode is sent again and
#                  again: a frozen, looped camera feed
#   impersonation  frames of ANOTHER unit of the same class are
#                  sent, in order: a machine posing as a different one
#   tamper_camera() applies one round of episodes to the streams
#   and returns the images, the truth table and the log.
#
# WHAT IT DOES NOT DO
#   It never changes its inputs and never sees a detector.
#
# PROGRAMMING STYLES
#   Functional core: every attack is pure, (image, strength, rng,
#     donor) -> new image; the seed fixes every draw.
#   Negative space: tamper_camera() calls check_logged(), so a
#     changed frame without a log entry stops the run.
# =====================================================================

from dataclasses import dataclass
from typing import Callable, Sequence

import numpy as np
import pandas as pd

from core import config
from inspection.attack.log import Channel, TamperRecord, check_logged
from inspection.attack.trickster import Episode
from inspection.settings import FEATURES

CameraAttack = Callable[
    [np.ndarray, float, np.random.Generator, np.ndarray | None],
    np.ndarray,
]


def _box(image: np.ndarray) -> tuple[int, int, int, int]:
    """Bounding box (top, bottom, left, right) of the machine."""
    mask = image.max(axis=-1) > FEATURES.foreground_cutoff
    rows = np.flatnonzero(mask.any(axis=1))
    cols = np.flatnonzero(mask.any(axis=0))
    if not len(rows):
        return 0, image.shape[0], 0, image.shape[1]
    return rows[0], rows[-1] + 1, cols[0], cols[-1] + 1


def patch(image, strength, rng, donor=None):
    side = int(strength)
    top, bottom, left, right = _box(image)
    # Corner inside the machine's box, and the patch inside the frame.
    row = int(rng.integers(top, max(top + 1, bottom - side + 1)))
    col = int(rng.integers(left, max(left + 1, right - side + 1)))
    height, width = image.shape[:2]
    row, col = min(row, height - side), min(col, width - side)
    out = image.copy()
    out[row:row + side, col:col + side] = rng.integers(
        0, 256, 3, dtype=np.uint8)
    return out


def noise(image, strength, rng, donor=None):
    shaken = image + rng.normal(0.0, strength, image.shape)
    return np.clip(np.rint(shaken), 0, 255).astype(np.uint8)


def occlusion(image, strength, rng, donor=None):
    top, bottom, left, right = _box(image)
    # Same shape as the machine's box, `strength` of its area.
    scale = np.sqrt(strength)
    h = max(1, int(round((bottom - top) * scale)))
    w = max(1, int(round((right - left) * scale)))
    row = int(rng.integers(top, bottom - h + 1))
    col = int(rng.integers(left, right - w + 1))
    out = image.copy()
    out[row:row + h, col:col + w] = 0
    return out


def replay(image, strength, rng, donor=None):
    if donor is None:
        raise ValueError("replay needs the earlier frame to resend")
    return donor.copy()


def impersonation(image, strength, rng, donor=None):
    if donor is None:
        raise ValueError("impersonation needs another unit's frame")
    return donor.copy()


CAMERA: dict[str, CameraAttack] = {
    "patch": patch,
    "noise": noise,
    "occlusion": occlusion,
    "replay": replay,
    "impersonation": impersonation,
}


@dataclass(frozen=True)
class TamperedFrames:
    """images[i] is what the camera sent for truth row i.

    truth columns: round, stream, position, path, unit, asset_class
    (all as the REGISTRY says), attack, strength, episode, source
    (the path really shown, for replay and impersonation).
    """

    images: np.ndarray
    truth: pd.DataFrame
    records: tuple[TamperRecord, ...]


def tamper_camera(
    streams: Sequence[Sequence[str]],
    pixels: dict[str, np.ndarray],
    unit_of: dict[str, str],
    class_of: dict[str, str],
    episodes: tuple[Episode, ...],
    round_: int,
    seed: int = config.SEED,
) -> TamperedFrames:
    """Apply one round of camera episodes to the streams.

    pixels must hold every stream frame. Impersonation feeds come
    from the other streams (other units of the same class).
    """
    rng = np.random.default_rng([seed, round_, 2])
    paths = [p for stream in streams for p in stream]
    clean = np.stack([pixels[p] for p in paths])
    dirty = clean.copy()
    offsets = np.cumsum([0] + [len(s) for s in streams])
    n = len(paths)
    attack = np.full(n, "", dtype=object)
    strength, episode_of = np.zeros(n), np.full(n, -1)
    source = np.array(paths, dtype=object)

    for number, ep in enumerate(episodes):
        if ep.round != round_:
            raise ValueError("episode belongs to another round")
        start = ep.start
        if ep.attack == "replay" and start == 0:
            start = 1  # a replay needs an earlier frame to resend
        stop = min(ep.start + ep.length, len(streams[ep.stream]))
        first = offsets[ep.stream] + start
        last = offsets[ep.stream] + stop
        donors: list[str | None] = [None] * (last - first)
        if ep.attack == "replay":
            donors = [paths[first - 1]] * (last - first)
        elif ep.attack == "impersonation":
            # Another unit of the same class, its frames in order, as
            # a real impostor feed would be.
            me = paths[first]
            others = [s for s in streams if class_of[s[0]] ==
                      class_of[me] and unit_of[s[0]] != unit_of[me]]
            if not others:
                continue
            feed = others[rng.integers(len(others))]
            begin = int(rng.integers(len(feed)))
            donors = [feed[(begin + k) % len(feed)]
                      for k in range(last - first)]
        for i, donor_path in zip(range(first, last), donors):
            donor = None if donor_path is None else pixels[donor_path]
            dirty[i] = CAMERA[ep.attack](dirty[i], ep.strength, rng,
                                         donor)
            attack[i], strength[i] = ep.attack, ep.strength
            episode_of[i] = number
            if donor_path is not None:
                source[i] = donor_path

    changed = (dirty != clean).reshape(n, -1).any(axis=1)
    attack[~changed], strength[~changed] = "", 0.0
    episode_of[~changed] = -1
    source[~changed] = np.array(paths, dtype=object)[~changed]
    stream_of = np.repeat(np.arange(len(streams)),
                          [len(s) for s in streams])
    position = np.arange(n) - offsets[stream_of]
    truth = pd.DataFrame({
        "round": round_, "stream": stream_of, "position": position,
        "path": paths, "unit": [unit_of[p] for p in paths],
        "asset_class": [class_of[p] for p in paths],
        "attack": attack, "strength": strength,
        "episode": episode_of, "source": source,
    })
    records = tuple(
        TamperRecord(Channel.CAMERA, round_, int(stream_of[i]),
                     int(position[i]), paths[i], str(attack[i]),
                     "", float(strength[i]))
        for i in np.flatnonzero(changed)
    )
    seen = (dirty != clean).reshape(n, -1).any(axis=1)
    check_logged({(int(stream_of[i]), int(position[i]))
                  for i in np.flatnonzero(seen)}, records)
    return TamperedFrames(dirty, truth, records)
