"""
test_visit.py
What:  Proves that visits are faked the way their name says, and that the vote is counted right.
       The tests of the real data skip themselves without the dataset folder.
Core:  every test
Shell: archive
"""

import numpy as np
import pandas as pd
import pytest

from core import config
from core.schema import SENSORS
from inspection.verdict import CLASS_OF_SUBCLASS, Status, Verdict
from navigate.maps.grid_map import parse_unit
from patrol_showcase.grade_visits import to_markdown
from patrol_showcase.settings import read_section
from patrol_showcase.startup import read_images
from patrol_showcase.visit import ATTACKS, CLEAN, SWAP, Archive, VisitSettings, judge, tamper

SECTION = read_section("inspector")
SETTINGS = VisitSettings(**{k: v for k, v in SECTION.items() if k != "grade_rounds"})
FRAMES, READINGS = SETTINGS.frames_per_visit, SETTINGS.readings_per_visit
UNIT = parse_unit("CNC-F")


def verdict(frames=0, readings=0, reasons=()):
    """Purpose: Part A's answer to a visit with this many odd frames and readings."""
    reasons = reasons or (("odd",) if frames or readings else ())
    status = Status.SUSPICIOUS if reasons else Status.TRUSTED
    return Verdict("CNC-F", "cnc", status, reasons, readings / READINGS, frames / FRAMES)


@pytest.fixture(scope="module")
def archive():
    """Purpose: Part A's test data, read once."""
    if not config.DATA_DIR.is_dir() or not config.TELEMETRY_CSV.is_file():
        pytest.skip("the dataset folder isn't here")
    return Archive("test", SETTINGS, read_images())


@pytest.mark.parametrize(
    ("answer", "is_new", "trusted"),
    [
        (verdict(), False, True),
        (verdict(frames=SETTINGS.odd_frames - 1), False, True),
        (verdict(frames=SETTINGS.odd_frames), False, False),
        (verdict(readings=SETTINGS.odd_readings - 1), False, True),
        (verdict(readings=SETTINGS.odd_readings), False, False),
        (
            verdict(reasons=("telemetry: readings look like ['plc'], registry says cnc",)),
            False,
            False,
        ),
        (verdict(), True, False),
    ],
)
def test_one_odd_sign_is_forgiven_several_are_not(answer, is_new, trusted):
    """Purpose: Part A alone accuses every second honest machine; a patrol can't work like that."""
    result, reasons = judge(answer, is_new, SETTINGS)
    assert result is trusted
    assert bool(reasons) is not trusted


def test_limits_must_be_reachable():
    """Purpose: a limit above the number of frames would trust everything."""
    with pytest.raises(ValueError):
        VisitSettings(8, 10, 9, 2, 0.3, 0)
    with pytest.raises(ValueError):
        VisitSettings(8, 10, 3, 2, 1.3, 0)


def test_clean_visit_shows_this_machine_only(archive):
    """Purpose: an honest visit with another machine's data would be a false alarm by design."""
    visit = archive.visit(UNIT, np.random.default_rng(0))
    assert visit.attack == CLEAN
    assert visit.frames.shape == (FRAMES, *config.IMAGE_SHAPE)
    assert len(visit.readings) == READINGS
    assert set(visit.readings["sub_class"].map(CLASS_OF_SUBCLASS)) == {"cnc"}


@pytest.mark.parametrize("attack", ATTACKS)
def test_every_attack_changes_its_own_channel_only(archive, attack):
    """Purpose: the log says what was faked, so it must be true."""
    rng = np.random.default_rng(0)
    visit = archive.visit(UNIT, rng)
    before = visit.frames.copy(), visit.readings.copy()
    fake = tamper(visit, attack, archive, rng)
    same_frames = np.array_equal(fake.frames, visit.frames)
    same_readings = fake.readings[list(SENSORS)].equals(visit.readings[list(SENSORS)])
    assert fake.attack == attack
    assert (same_frames, same_readings) == (
        attack.startswith("telemetry"),
        not attack.startswith("telemetry"),
    )
    assert np.array_equal(visit.frames, before[0]) and visit.readings.equals(before[1])
    if attack == SWAP:
        assert "cnc" not in set(fake.readings["sub_class"].map(CLASS_OF_SUBCLASS))


def test_unknown_machine_is_known_to_be_unknown(archive):
    """Purpose: DRN-A is on every map, but no model has ever seen it."""
    assert "DRN-A" in archive.new_units
    assert str(UNIT) not in archive.new_units


def test_report_counts_honest_and_faked_visits_apart():
    """Purpose: a false alarm and a caught attack look alike in the data, not in the report."""
    rows = [(CLEAN, False, True, False), (CLEAN, False, False, False), (CLEAN, True, True, True)]
    rows += [(attack, False, True, True) for attack in ATTACKS]
    table = pd.DataFrame(rows, columns=["attack", "is_new", "part_a", "vote"])
    text = to_markdown(table[~table["is_new"]], table)
    assert "| honest, test data | 50% | 0% |" in text
    assert f"| faked: {SWAP} | 100% | 100% |" in text
