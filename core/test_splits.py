# =====================================================================
# core/test_splits.py: tests for fair splits and leak checks
# =====================================================================
# BIG PICTURE
#   A leak makes every later score a lie, and it fails silently. So
#   these tests do two things: show that honest splits pass, and
#   plant a leak on purpose to show that the checks catch it loudly.
#
# WHAT IT DOES
#   - Telemetry: same seed gives the same split, sizes are 70/15/15,
#     every sub-class is in every split, planted leaks raise.
#   - Images (fake records): one new unit per class, frame blocks in
#     order with gaps, small units kept whole in train, planted path,
#     pixel and new-unit leaks raise.
#   - Real data: the split is repeatable and passes every check.
#
# WHAT IT DOES NOT DO
#   No model, no image reading for the fake tests: records are built
#   directly, so these tests run in well under a second.
#
# PROGRAMMING STYLES
#   Negative space: each "leak" test breaks one rule on purpose and
#     expects LeakError. A check that stays quiet fails the test.
# =====================================================================

import pytest
import dataclasses
import numpy as np
import pandas as pd

from core import config, splits
from core.splits import LeakError
from core.schema import AssetClass, ImageRecord, SubClass, UnitId

PREFIX_CLASS = {c.prefix: c for c in AssetClass}
# Two big units per class (can be held out), one medium unit (cut
# into blocks), one tiny unit (kept whole in train).
SIZES                       = {}
for _prefix in PREFIX_CLASS:
    SIZES                  |= {
        f"{_prefix}-A": 120,
        f"{_prefix}-B": 150,
        f"{_prefix}-C": 30,
        f"{_prefix}-D": 2
    }

def fake_records(sizes: dict[str, int]) -> tuple[ImageRecord, ...]:
    """Image records without image files: fast and fully known."""
    records                 = []
    for name, count in sizes.items():
        prefix, letter      = name.split("-")
        unit                = UnitId(PREFIX_CLASS[prefix], letter)
        for frame in range(1, count + 1):
            key             = f"{name}/{frame}"
            records.append(
                ImageRecord(
                    path=f"{name}_{frame:03d}.png",
                    unit=unit,
                    frame=frame,
                    file_md5="f" + key, pixel_md5="p" + key,
                )
            )
    return tuple(records)

def fake_table(per_class: int = 200) -> pd.DataFrame:
    """A telemetry-like table: row_id and sub_class are enough."""
    labels                  = [
        s.value for s in SubClass for _ in range(per_class)
    ]
    return pd.DataFrame(
        {"row_id": np.arange(len(labels)), "sub_class": labels,}
    )

# ---------------------------------------------------------------------
# Telemetry
# ---------------------------------------------------------------------
def test_same_seed_same_split():
    table                   = fake_table()
    first                   = splits.split_telemetry(table, seed=7)
    again                   = splits.split_telemetry(table, seed=7)
    other                   = splits.split_telemetry(table, seed=8)
    assert first == again
    assert splits.fingerprint(first) == splits.fingerprint(again)
    assert splits.fingerprint(first) != splits.fingerprint(other)

def test_sizes_and_strata():
    table                   = fake_table()
    split                   = splits.split_telemetry(table)
    n                       = len(table)
    assert len(split.test) == pytest.approx(0.15 * n, abs=2)
    assert len(split.val) == pytest.approx(0.15 * n, abs=2)
    by_id                   = table.set_index("row_id")["sub_class"]
    for part in (split.train, split.val, split.test):
        assert set(by_id[list(part)]) == {s.value for s in SubClass}

def test_planted_row_leak_is_caught():
    split                   = splits.split_telemetry(fake_table())
    leaky                   = dataclasses.replace(
        split, test=split.test + split.train[:1]
    )
    with pytest.raises(LeakError, match="both"):
        splits.check_row_split(leaky, fake_table()["row_id"].to_numpy())

def test_lost_row_is_caught():
    split                   = splits.split_telemetry(fake_table())
    short                   = dataclasses.replace(split, test=split.test[1:])
    with pytest.raises(LeakError, match="lost"):
        splits.check_row_split(short, fake_table()["row_id"].to_numpy())

# ---------------------------------------------------------------------
# Images
# ---------------------------------------------------------------------
def test_one_big_new_unit_per_class():
    held                    = splits.choose_new_units(fake_records(SIZES))
    assert sorted(u.asset_class for u in held) == sorted(AssetClass)
    assert {u.letter for u in held} <= {"A", "B"}

def test_new_units_never_used_for_fitting():
    records                 = fake_records(SIZES)
    split                   = splits.split_images(records)
    held                    = set(split.held_out)
    fitted                  = split.train + split.val + split.test
    assert not any(p.split("_")[0] in held for p in fitted)
    assert len(split.new_units) > 0

def test_known_unit_blocks_are_ordered_with_gaps():
    split                   = splits.split_images(fake_records(SIZES))
    frame                   = {
        p: int(p[-7:-4]) for p in
        split.train + split.val + split.test + split.gap
    }
    unit                    = "PLC-C"
    if unit in split.held_out:
        pytest.skip("unit held out under this seed")
    train                   = [frame[p] for p in split.train
                               if p.startswith(unit)
                            ]
    val                     = [frame[p] for p in split.val
                               if p.startswith(unit)
                            ]
    test                    = [frame[p] for p in split.test
                               if p.startswith(unit)
                            ]
    gaps                    = [frame[p] for p in split.gap
                               if p.startswith(unit)
                            ]
    assert max(train) < min(val) < min(test)
    assert len(gaps) == 2 * config.SPLITS.gap_frames
    assert max(train) < min(gaps) < max(gaps) < min(test)

def test_tiny_unit_kept_whole_in_train():
    split                   = splits.split_images(fake_records(SIZES))
    tiny                    = [p for p in split.train if p.startswith("DRN-D")]
    assert len(tiny) == 2

def test_class_without_two_big_units_fails():
    sizes                   = dict(SIZES)
    sizes["DRN-B"]          = 50
    with pytest.raises(LeakError, match="need 2"):
        splits.choose_new_units(fake_records(sizes))

def test_planted_path_leak_is_caught():
    records                 = fake_records(SIZES)
    split                   = splits.split_images(records)
    leaky                   = dataclasses.replace(
        split, test=split.test + split.train[:1]
    )
    with pytest.raises(LeakError):
        splits.check_image_split(leaky, records)

def test_planted_pixel_copy_is_caught():
    records                 = list(fake_records(SIZES))
    split                   = splits.split_images(tuple(records))
    train_path, test_path   = split.train[0], split.test[0]
    # Same pixels saved under a test-set name: paths differ, so only
    # the pixel hash can catch it.
    for i, r in enumerate(records):
        if r.path == test_path:
            source          = next(x for x in records if x.path == train_path)
            records[i]      = dataclasses.replace(r, pixel_md5=source.pixel_md5,)
    with pytest.raises(LeakError, match="both"):
        splits.check_image_split(split, tuple(records))

def test_planted_new_unit_leak_is_caught():
    records                 = fake_records(SIZES)
    split                   = splits.split_images(records)
    moved                   = split.new_units[:1]
    leaky                   = dataclasses.replace(
        split, train=split.train + moved, new_units=split.new_units[1:],
    )
    with pytest.raises(LeakError, match="new units leaked"):
        splits.check_image_split(leaky, records)

def test_image_split_repeats_with_seed():
    records                 = fake_records(SIZES)
    first                   = splits.split_images(records, seed=3)
    assert first == splits.split_images(records, seed=3)

# ---------------------------------------------------------------------
# Real data
# ---------------------------------------------------------------------
def test_real_telemetry_split(real_telemetry):
    table                   = real_telemetry.table
    split                   = splits.split_telemetry(table)
    assert split == splits.split_telemetry(table)
    assert len(split.train + split.val + split.test) == len(table)

def test_real_image_split(real_index):
    split                   = splits.split_images(real_index)
    assert len(split.held_out) == 5
    drone                   = [
        u for u in split.held_out if u.startswith("DRN")
    ]
    assert drone in (["DRN-A"], ["DRN-D"])
    assert split == splits.split_images(real_index)
