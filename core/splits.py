# =====================================================================
# core/splits.py: fair train / validation / test splits
# =====================================================================
# BIG PICTURE
#   A score only means something if the test data was never seen in
#   training. Step 0 measured what a careless split costs: colour
#   features scored 0.998 on a file split and 0.50 on a unit split.
#   This file makes every split once, the same way for every model,
#   and proves that nothing leaks across it.
#
# WHAT IT DOES
#   - Telemetry: splits rows 70/15/15, stratified by the 7
#     sub-classes, so the 492 override arms land in every split.
#   - Images, two questions, two kinds of held-out data:
#     * New units: one whole unit per class is held aside. No frame
#       of it is used to fit anything. It answers "does a machine we
#       never saw raise false alarms?" (A8).
#     * Known units: each is cut into train | val | test blocks of
#       frames, with a gap at each border. The unit check (D20) must
#       know every unit it guards, so its val and test frames come
#       from known units, never from frames it trained on.
#   - check_* functions raise LeakError if any row, file or pixel
#     hash sits in two splits.
#   - fingerprint() gives a split a short ID, so later steps can
#     prove they use the split the model was trained on.
#
# WHAT IT DOES NOT DO
#   - It reads no files. Data comes in from core/schema.py.
#   - It never shuffles frames inside a known unit. Blocks keep
#     neighbouring (near-identical) frames on the same side.
#
# PROGRAMMING STYLES
#   Negative space: the checks state what must never happen (an id
#     in two splits, a new unit in training) and raise if it does.
#   Functional core: every function is pure; same inputs and seed,
#     same split. Nothing here prints or writes.
#   Type-driven design: RowSplit and ImageSplit are frozen, so a
#     split cannot be changed after it is checked.
# =====================================================================

import json
import hashlib
import numpy as np
import pandas as pd
from collections import defaultdict
from dataclasses import asdict, dataclass
from sklearn.model_selection import train_test_split

from core import config
from core.schema import AssetClass, ImageRecord, UnitId


class LeakError(AssertionError):
    """Something sits in two splits that must never share it."""

# ---------------------------------------------------------------------
# Shared check
# ---------------------------------------------------------------------
def check_disjoint(groups: dict[str, tuple]) -> None:
    """Raise LeakError if any item appears in two named groups."""
    seen: dict[object, str]         = {}
    for name, items in groups.items():
        for item in items:
            if item in seen and seen[item] != name:
                raise LeakError(
                    f"{item!r} is in both {seen[item]} and {name}"
                )
            seen[item] = name

# ---------------------------------------------------------------------
# Telemetry
# ---------------------------------------------------------------------
@dataclass(frozen=True)
class RowSplit:
    """Telemetry split, as sorted row_ids from core/schema.py."""
    train                           : tuple[int, ...]
    val                             : tuple[int, ...]
    test                            : tuple[int, ...]

def split_telemetry(
    table                           : pd.DataFrame,
    seed                            : int                   = config.SEED,
    settings                        : config.SplitConfig    = config.SPLITS,
) -> RowSplit:
    """Stratified 3-way split of the clean telemetry table."""
    ids                             = table["row_id"].to_numpy()
    labels                          = table["sub_class"].to_numpy()
    if len(set(ids)) != len(ids):
        raise LeakError("row_id repeats inside the table")
    # Two cuts: first the test share, then validation out of the
    # rest. The second fraction is rescaled so both end up as shares
    # of the whole table.
    rest, test, rest_labels, _      = train_test_split(
        ids, labels, test_size=settings.test_frac,
        stratify=labels, random_state=seed,
    )
    val_share                       = settings.val_frac / (
                                        1.0 - settings.test_frac
                                    )
    train, val                      = train_test_split(
        rest, test_size=val_share, stratify=rest_labels, random_state=seed,
    )
    split = RowSplit(
        train                       = tuple(sorted(int(i) for i in train)),
        val                         = tuple(sorted(int(i) for i in val)),
        test                        = tuple(sorted(int(i) for i in test)),
    )
    check_row_split(split, ids)
    return split

def check_row_split(split: RowSplit, ids: np.ndarray) -> None:
    """No row in two splits, and every row in exactly one."""
    check_disjoint(asdict(split))
    used                            = (
                                        len(split.train) +
                                        len(split.val) +
                                        len(split.test)
                                    )
    if used != len(ids) or set(split.train + split.val + split.test) != set(ids):
        raise LeakError("rows were lost or invented by the split")

# ---------------------------------------------------------------------
# Images
# ---------------------------------------------------------------------
@dataclass(frozen=True)
class ImageSplit:
    """
    Image split, as sorted paths from the image index.

    Gap holds border frames that are used nowhere. held_out names
    the new units; all their frames are in new_units.
    """
    train                       : tuple[str, ...]
    val                         : tuple[str, ...]
    test                        : tuple[str, ...]
    new_units                   : tuple[str, ...]
    gap                         : tuple[str, ...]
    held_out                    : tuple[str, ...]

def _frames_by_unit(records: tuple[ImageRecord, ...],
) -> dict[UnitId, list[ImageRecord]]:
    units                       : dict[UnitId, list[ImageRecord]] = defaultdict(list)
    for record in records:
        units[record.unit].append(record)
    for frames in units.values():
        frames.sort(key=lambda r: r.frame)
    return dict(sorted(units.items()))

def choose_new_units(
    records: tuple[ImageRecord, ...],
    seed: int = config.SEED,
    settings: config.SplitConfig = config.SPLITS,
) -> tuple[UnitId, ...]:
    """
    Pick one unit per class to hold aside as new equipment.

    Only units with at least min_holdout_frames frames can be picked,
    and a class needs two of them, so one big unit stays known.
    """
    rng                             = np.random.default_rng(seed)
    units                           = _frames_by_unit(records)
    chosen                          = []
    for asset_class in AssetClass:
        big                         = [
            u for u, f in units.items()
            if u.asset_class == asset_class
            and len(f) >= settings.min_holdout_frames
        ]
        if len(big) < 2:
            raise LeakError(
                f"{asset_class}: {len(big)} unit(s) with "
                f">= {settings.min_holdout_frames} frames; need 2"
            )
        chosen.append(big[rng.integers(len(big))])
    return tuple(chosen)

def _cut_blocks(n: int, settings: config.SplitConfig,
) -> tuple[slice, slice, slice, list[int]]:
    """Positions for train | gap | val | gap | test inside a unit."""
    n_test                      = max(1, round(n * settings.test_frac))
    n_val                       = max(1, round(n * settings.val_frac))
    gap                         = settings.gap_frames
    n_train                     = n - n_val - n_test - 2 * gap
    val_start                   = n_train + gap
    test_start                  = val_start + n_val + gap
    gaps                        = [
        *range(n_train, val_start), *range(val_start + n_val, test_start)
    ]
    return (
        slice(0, n_train),
        slice(val_start, val_start + n_val),
        slice(test_start, n),
        gaps
    )

def split_images(records: tuple[ImageRecord, ...], seed: int = config.SEED,
    settings: config.SplitConfig = config.SPLITS,) -> ImageSplit:
    """New units held aside; known units cut into frame blocks."""
    held                        = set(choose_new_units(records, seed, settings))
    parts: dict[str, list[str]] = defaultdict(list)
    for unit, frames in _frames_by_unit(records).items():
        paths                   = [r.path for r in frames]
        if unit in held:
            parts["new_units"] += paths
        elif len(paths) < settings.min_block_frames:
            parts["train"]     += paths
        else:
            train, val, test, gaps = _cut_blocks(len(paths), settings)
            parts["train"]     += paths[train]
            parts["val"]       += paths[val]
            parts["test"]      += paths[test]
            parts["gap"]       += [paths[i] for i in gaps]
    split                       = ImageSplit(
        **{k: tuple(sorted(parts[k])) for k in
           ("train", "val", "test", "new_units", "gap")},
        held_out=tuple(sorted(str(u) for u in held)),
    )
    check_image_split(split, records)
    return split

def check_image_split(split: ImageSplit, records: tuple[ImageRecord, ...],) -> None:
    """Prove the image split cannot leak, in four ways."""
    groups                      = {
        k: getattr(split, k) for k in ("train", "val", "test", "new_units", "gap")
    }
    by_path                     = {r.path: r for r in records}
    # 1. No file path in two groups.
    check_disjoint(groups)
    # 2. Every image used exactly once; none invented.
    used                        = [
        p for paths in groups.values() for p in paths
    ]
    if len(used) != len(records) or set(used) != set(by_path):
        raise LeakError("images were lost or invented by the split")
    # 3. No identical bytes or pixels in two groups (a copied file
    #    under a new name would pass check 1 but fail here).
    for field in ("file_md5", "pixel_md5"):
        check_disjoint({
            k: tuple(getattr(by_path[p], field) for p in v)
            for k, v in groups.items()
        })
    # 4. A new unit has no frame anywhere a model could fit on.
    fitted                      = split.train + split.val + split.test
    leaked                      = {
        str(by_path[p].unit) for p in fitted
    } & set(split.held_out)
    if leaked:
        raise LeakError(f"new units leaked into fitting: {leaked}")

# ---------------------------------------------------------------------
# Identity
# ---------------------------------------------------------------------
def fingerprint(split: RowSplit | ImageSplit) -> str:
    """Short ID of a split. Same split, same ID, on any machine."""
    text                        = json.dumps(asdict(split), sort_keys=True)
    return hashlib.md5(text.encode()).hexdigest()[:12]

# ---------------------------------------------------------------------
# Imperative shell: the Step 2 summary
# ---------------------------------------------------------------------
def main() -> None:
    from core import schema
    telemetry                   = schema.load_telemetry()
    rows = split_telemetry(telemetry.table)
    print(
        "TELEMETRY rows  train",
        len(rows.train), "val",
        len(rows.val), "test",
        len(rows.test), "id",
        fingerprint(rows)
    )
    images = split_images(schema.build_image_index())
    print("IMAGES held-out units:", ", ".join(images.held_out))
    print(
        "IMAGES files train", len(images.train),
        "val", len(images.val),
        "test", len(images.test),
        "new_units", len(images.new_units),
        "gap", len(images.gap),
        "id", fingerprint(images)
    )

if __name__ == "__main__":
    main()
