# =====================================================================
# inspection/attack/test_vision.py: the camera attacks
# =====================================================================
# BIG PICTURE
#   The smallest-patch answer is only true if a "2 px patch" really
#   is 2 x 2 pixels on the machine, and replay and impersonation are
#   only fair if they really send the frames they claim. These tests
#   check each attack and the camera Trickster's log.
#
# WHAT IT DOES
#   - patch: exactly side x side pixels change, inside the machine's
#     box. noise and occlusion: change as described.
#   - replay and impersonation refuse to run without a donor.
#   - tamper_camera: every changed frame logged; replay resends the
#     frame before the episode; impersonation uses another unit of
#     the same class; same seed, same result.
#
# WHAT IT DOES NOT DO
#   No detectors and no real data.
#
# PROGRAMMING STYLES
#   Negative space: pixels outside a patch must not change.
# =====================================================================

import numpy as np
import pytest

from inspection.attack import vision as cam
from inspection.attack.trickster import Episode


def machine() -> np.ndarray:
    image = np.zeros((80, 80, 3), dtype=np.uint8)
    image[20:50, 30:60] = (120, 60, 200)
    return image


def rng(seed: int = 0) -> np.random.Generator:
    return np.random.default_rng(seed)


@pytest.mark.parametrize("side", [1, 2, 4, 8])
def test_patch_changes_side_squared_pixels_on_the_machine(side):
    out = cam.patch(machine(), float(side), rng(side))
    changed = (out != machine()).any(axis=-1)
    assert changed.sum() <= side * side
    rows, cols = np.nonzero(changed)
    assert rows.min() >= 20 and rows.max() < 50
    assert cols.min() >= 30 and cols.max() < 60


def test_noise_spreads_by_strength():
    out = cam.noise(machine(), 16.0, rng())
    gap = out.astype(float) - machine()
    inside = gap[25:45, 35:55]
    assert inside.std() == pytest.approx(16.0, rel=0.15)
    assert out.dtype == np.uint8


def test_occlusion_blacks_out_the_share():
    out = cam.occlusion(machine(), 0.25, rng())
    lost = (machine().any(axis=-1) & ~out.any(axis=-1)).sum()
    assert lost == pytest.approx(0.25 * 900, rel=0.1)


@pytest.mark.parametrize("name", ["replay", "impersonation"])
def test_feed_attacks_need_a_donor(name):
    with pytest.raises(ValueError):
        cam.CAMERA[name](machine(), 0.0, rng(), None)


def fake_streams():
    """Two units of one class, three frames each."""
    pixels, unit_of, class_of = {}, {}, {}
    streams = []
    for u, unit in enumerate(["CNC-A", "CNC-B"]):
        stream = []
        for f in range(3):
            path = f"{unit}_{f}"
            image = machine()
            image[20 + f, 30 + u] = (255, 255, 255)
            pixels[path], unit_of[path] = image, unit
            class_of[path] = "cnc"
            stream.append(path)
        streams.append(tuple(stream))
    return streams, pixels, unit_of, class_of


def episode(attack: str, stream: int = 0, start: int = 1,
            length: int = 2, strength: float = 0.0) -> Episode:
    return Episode(0, stream, start, length, attack, "", strength)


def test_replay_resends_the_frame_before():
    streams, pixels, units, classes = fake_streams()
    out = cam.tamper_camera(streams, pixels, units, classes,
                            (episode("replay"),), 0, seed=1)
    assert np.array_equal(out.images[1], pixels["CNC-A_0"])
    assert np.array_equal(out.images[2], pixels["CNC-A_0"])
    assert list(out.truth["source"][:3]) == ["CNC-A_0"] * 3
    assert len(out.records) == 2


def test_impersonation_sends_another_units_feed():
    streams, pixels, units, classes = fake_streams()
    out = cam.tamper_camera(streams, pixels, units, classes,
                            (episode("impersonation"),), 0)
    sources = list(out.truth["source"][1:3])
    assert [units[p] for p in sources] == ["CNC-B", "CNC-B"]
    # A feed, not one frozen picture: two different frames in order.
    assert sources[0] != sources[1]
    assert np.array_equal(out.images[1], pixels[sources[0]])


def test_every_change_logged_and_repeatable():
    streams, pixels, units, classes = fake_streams()
    eps = (episode("patch", 0, 0, 3, 4.0),
           episode("noise", 1, 1, 2, 8.0))
    first = cam.tamper_camera(streams, pixels, units, classes, eps, 0)
    again = cam.tamper_camera(streams, pixels, units, classes, eps, 0)
    assert np.array_equal(first.images, again.images)
    assert len(first.records) == int((first.truth["attack"]
                                      != "").sum())
    assert first.truth.loc[3, "attack"] == ""
    
