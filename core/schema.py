# =====================================================================
# core/schema.py: the data gate (names, types and checks)
# =====================================================================
# BIG PICTURE
#   Raw data arrives with dungeon names (orc, halfling, stench). This
#   file is the only door from DATA/ into the project. Everything
#   that passes through it has factory names, the right types, and
#   no known faults. Every later step trusts what comes out of here
#   and never opens the raw files itself.
#
# WHAT IT DOES
#   - Telemetry: reads the CSV, checks the header and the classes,
#     translates names, drops rows with a blank sensor and the rows
#     in config.QUARANTINE_ROWS, and reports every drop by row_id.
#   - Labels each row with one of 7 sub-classes, built from its class
#     and its two flags (remote_override, in_motion).
#   - Images: reads every PNG once, checks its name and shape, and
#     records class, unit, frame, file hash and pixel hash.
#   - Stops at once on an unknown class, a missing column, a bad file
#     name or a wrong image shape.
#
# WHAT IT DOES NOT DO
#   - It never writes to DATA/. Raw files stay exactly as received.
#   - It does not split data (core/splits.py) or fill blanks. A blank
#     is a dropped row, never a guessed value.
#   - It does not choose features. It only names which columns may
#     never be features (FLAGS and risk_index).
#
# PROGRAMMING STYLES
#   Type-driven design: AssetClass, SubClass, UnitId and ImageRecord
#     are types, so "cnc" vs "orc" mix-ups cannot pass silently.
#   Parse, don't validate: raw text goes in, typed records come out.
#     After the gate, no later file re-checks the raw format.
#   Design by contract (fail fast): every rule breach raises
#     SchemaError with the reason, before any model sees the data.
#   Functional core, imperative shell: all functions return values
#     and change nothing; only main() at the bottom prints.
# =====================================================================

import re
import hashlib
import numpy as np
import pandas as pd
import imageio.v3 as iio

from enum import StrEnum
from pathlib import Path
from dataclasses import dataclass
from collections import defaultdict


from core import config


class SchemaError(ValueError):
    """Raw data broke a rule the whole project relies on."""

# ---------------------------------------------------------------------
# Naming Convention used everywhere
# ---------------------------------------------------------------------
class AssetClass(StrEnum):
    """The five machine types. StrEnum: each member is also a str."""

    DRONE                   = "drone"
    AGV                     = "agv"
    PLC                     = "plc"
    ROBOT_ARM               = "robot_arm"
    CNC                     = "cnc"

    @property
    def prefix(self) -> str:
        """Three letters for unit IDs, as in CNC-D."""
        return UNIT_PREFIX[self]

UNIT_PREFIX: dict[AssetClass, str] = {
    AssetClass.DRONE        : "DRN",
    AssetClass.AGV          : "AGV",
    AssetClass.PLC          : "PLC",
    AssetClass.ROBOT_ARM    : "ARM",
    AssetClass.CNC          : "CNC",
}

# The CSV has "winged_rat"; the image folder has "wingedrat". Both mapped here
RAW_CLASS: dict[str, AssetClass] = {
    "winged_rat"            : AssetClass.DRONE,
    "wingedrat"             : AssetClass.DRONE,
    "lizard"                : AssetClass.AGV,
    "halfling"              : AssetClass.PLC,
    "human"                 : AssetClass.ROBOT_ARM,
    "orc"                   : AssetClass.CNC,
}

class SubClass(StrEnum):
    """The 7 telemetry targets of A1: class plus what the flags say."""

    DRONE                   = "drone"
    PLC                     = "plc"
    CNC                     = "cnc"
    ROBOT_ARM_NORMAL        = "robot_arm_normal"
    ROBOT_ARM_OVERRIDE      = "robot_arm_override"
    AGV_DOCKED              = "agv_docked"
    AGV_MOVING              = "agv_moving"

# Raw header -> code name. The order is the CSV's own order, so the
# header check below compares the whole header, not just a set.
RAW_COLUMNS: dict[str, str] = {
    "species"               : "asset_class",
    "stench"                : "voc_ppm",
    "sound"                 : "noise_db",
    "intelligence"          : "cpu_load",
    "weight"                : "mass_kg",
    "height"                : "height_cm",
    "strength"              : "torque_nm",
    "heat"                  : "temp_c",
    "magic"                 : "remote_override",
    "flight"                : "in_motion",
    "bribe"                 : "risk_index",
}

# The 7 physical sensors: the only columns a model may learn from.
SENSORS: tuple[str, ...]    = (
                                "voc_ppm",
                                "noise_db",
                                "cpu_load",
                                "mass_kg",
                                "height_cm",
                                "torque_nm",
                                "temp_c",
                            )
# The flags only for BUILDING the sub-class labels.
FLAGS: tuple[str, ...]      = ("remote_override", "in_motion")
# risk_index is non-zero for robot arms only: a free shortcut (D5).
NEVER_FEATURES: tuple[str, ...] = FLAGS + ("risk_index",)

# Which classes may raise each flag. Step 0 confirmed these on all
# 10,000 rows. A flag elsewhere would make a row with no sub-class.
FLAG_ALLOWED: dict[str, frozenset[AssetClass]] = {
    "remote_override"   : frozenset({AssetClass.ROBOT_ARM}),
    "in_motion"         : frozenset({AssetClass.DRONE, AssetClass.AGV}),
}

# ---------------------------------------------------------------------
# Telemetry gate
# ---------------------------------------------------------------------
@dataclass(frozen=True)
class GateReport:
    """What the gate dropped and why"""

    rows_read               : int
    blank_rows              : tuple[int, ...]
    quarantined             : tuple[int, ...]
    rows_kept               : int

    def summary(self) -> str:
        return (
            f"read {self.rows_read}, dropped {len(self.blank_rows)} "
            f"with a blank sensor, dropped {len(self.quarantined)} "
            f"quarantined {list(self.quarantined)}, "
            f"kept {self.rows_kept}"
        )

@dataclass(frozen=True)
class Telemetry:
    """
    Clean, translated telemetry plus the report of what was cut.

    table columns: row_id, asset_class, sub_class, the 7 SENSORS,
    remote_override, in_motion (bool) and risk_index.
    """

    table                   : pd.DataFrame
    report                  : GateReport

def _check_header(columns: list[str]) -> None:
    """Fail fast unless the header is exactly the expected one."""
    expected                = list(RAW_COLUMNS)
    if columns == expected:
        return
    missing                 = [c for c in expected if c not in columns]
    extra                   = [c for c in columns if c not in expected]
    raise SchemaError(
        f"CSV header mismatch: "
        f"missing {missing}, "
        f"extra {extra}, "
        f"got {columns}"
    )

def _check_flags(table: pd.DataFrame) -> None:
    """Flags must be 0 or 1, and only on the classes allowed."""
    for flag, allowed in FLAG_ALLOWED.items():
        values              = table[flag]
        if not values.isin([0, 1]).all():
            raise SchemaError(
                f"{flag} must be 0 or 1 in every row"
            )
        raised              = table.loc[values == 1, "asset_class"]
        wrong               = sorted(set(raised) - set(allowed))
        if wrong:
            raise SchemaError(
                f"{flag} raised on {wrong}"
            )

def label_subclasses(table: pd.DataFrame) -> pd.Series:
    """Return the 7 sub-class labels; leaves the input untouched."""
    label                   = table["asset_class"].astype(str).copy()
    arm                     = table["asset_class"] == AssetClass.ROBOT_ARM
    agv                     = table["asset_class"] == AssetClass.AGV
    override                = table["remote_override"] == 1
    moving                  = table["in_motion"] == 1
    label[arm & override]   = SubClass.ROBOT_ARM_OVERRIDE.value
    label[arm & ~override]  = SubClass.ROBOT_ARM_NORMAL.value
    label[agv & moving]     = SubClass.AGV_MOVING.value
    label[agv & ~moving]    = SubClass.AGV_DOCKED.value
    return label.rename("sub_class")

def load_telemetry(
    path                    : Path = config.TELEMETRY_CSV,
    quarantine              : dict[int, str] = config.QUARANTINE_ROWS,
) -> Telemetry:
    """Read the raw CSV and return clean, translated telemetry."""
    if not path.is_file():
        raise FileNotFoundError(
            f"telemetry CSV not found: {path}"
        )
    raw                     = pd.read_csv(path)
    _check_header(list(raw.columns))
    unknown                 = sorted(
        set(raw["species"].dropna()) - set(RAW_CLASS)
    )
    if unknown or raw["species"].isna().any():
        raise SchemaError(
            f"unknown or blank class: {unknown}"
        )
    table                   = raw.rename(columns=RAW_COLUMNS)
    # Plain strings in the table; AssetClass is a str, so comparing
    # with AssetClass.CNC or with "cnc" gives the same answer.
    table["asset_class"]    = [RAW_CLASS[s].value for s in raw["species"]]
    # row_id keeps the original CSV position (line = row_id + 2). It
    # follows each row through splits, so any odd score can be traced
    # back to its exact line in the raw file.
    table.insert(0, "row_id", np.arange(len(table)))
    _check_flags(table)
    # A quarantined id that is not in the file means the CSV changed
    # since Step 0, so the reason written next to it may be stale.
    absent                  = sorted(set(quarantine) - set(table["row_id"]))
    if absent:
        raise SchemaError(
            f"quarantined rows not in the CSV: {absent}"
        )
    blank                   = table[list(SENSORS)].isna().any(axis=1)
    held                    = table["row_id"].isin(list(quarantine))
    clean                   = table.loc[~blank & ~held].copy()
    clean["sub_class"]      = label_subclasses(clean)
    for flag in FLAGS:
        clean[flag]         = clean[flag].astype(bool)
    order                   = [
        "row_id",
        "asset_class",
        "sub_class",
        *SENSORS,
        *FLAGS,
        "risk_index"
    ]
    report                  = GateReport(
        rows_read           = len(table),
        blank_rows          = tuple(int(i) for i in table.loc[blank, "row_id"]),
        quarantined         = tuple(sorted(int(i) for i in quarantine)),
        rows_kept           = len(clean),
    )
    return Telemetry(clean[order].reset_index(drop=True), report)

# ---------------------------------------------------------------------
# Image gate
# ---------------------------------------------------------------------
# <raw class>_<one capital letter><three digits>.png, e.g. orc_D090.
NAME_PATTERN                = re.compile(
    r"(?P<raw>[a-z_]+)_(?P<letter>[A-Z])(?P<frame>\d{3})\.png"
)

@dataclass(frozen=True, order=True)
class UnitId:
    """One machine: a class plus a letter. One letter = one design."""

    asset_class             : AssetClass
    letter                  : str

    def __post_init__(self) -> None:
        if not re.fullmatch(r"[A-Z]", self.letter):
            raise SchemaError(
                f"unit letter must be A-Z: {self.letter}"
            )

    def __str__(self) -> str:
        return f"{self.asset_class.prefix}-{self.letter}"

@dataclass(frozen=True)
class ImageRecord:
    """
    Everything known about one image, read once at the gate.

    file_md5 catches byte-identical copies. pixel_md5 catches images
    that look identical but were saved differently. Step 2 uses both
    to prove no image sits in two splits.
    """
    path                    : str
    unit                    : UnitId
    frame                   : int
    file_md5                : str
    pixel_md5               : str

    @property
    def asset_class(self) -> AssetClass:
        return self.unit.asset_class

def parse_image_name(name: str, folder: str) -> tuple[UnitId, int]:
    """File name -> (unit, frame). Fails on any name that is off."""
    match                   = NAME_PATTERN.fullmatch(name)
    if match is None:
        raise SchemaError(
            f"bad image file name: {folder}/{name}"
        )
    if match["raw"] != folder:
        raise SchemaError(
            f"{name} sits in the wrong folder {folder}"
        )
    if folder not in RAW_CLASS:
        raise SchemaError(
            f"unknown image class folder: {folder}"
        )
    unit                    = UnitId(RAW_CLASS[folder], match["letter"])
    return unit, int(match["frame"])

def read_image(path: Path) -> np.ndarray:
    """Read one PNG and prove it has the shape every model expects."""
    image                   = iio.imread(path)
    if image.shape != config.IMAGE_SHAPE or image.dtype != np.uint8:
        raise SchemaError(
            f"{path.name}: {image.shape} {image.dtype}, expected "
            f"{config.IMAGE_SHAPE} uint8"
        )
    return image

def build_image_index(root: Path = config.IMAGE_DIR,) -> tuple[ImageRecord, ...]:
    """Read every image once; return one record per file, sorted."""
    if not root.is_dir():
        raise FileNotFoundError(
            f"image folder not found: {root}"
        )
    records = []
    for folder in sorted(p for p in root.iterdir() if p.is_dir()):
        # Every file is checked, not only *.png, so a stray file in a
        # class folder stops the run instead of hiding in it.
        for path in sorted(p for p in folder.iterdir() if p.is_file()):
            unit, frame     = parse_image_name(path.name, folder.name)
            image           = read_image(path)
            records.append(ImageRecord(
                path        = f"{folder.name}/{path.name}",
                unit        = unit,
                frame       = frame,
                file_md5    = hashlib.md5(path.read_bytes()).hexdigest(),
                pixel_md5   = hashlib.md5(image.tobytes()).hexdigest(),
            ))
    if not records:
        raise SchemaError(
            f"no images found under {root}"
        )
    return tuple(records)

def find_duplicates(records: tuple[ImageRecord, ...],) -> tuple[tuple[str, ...], ...]:
    """Groups of paths whose pixels are exactly the same."""
    groups: dict[str, list[str]] = defaultdict(list)
    for record in records:
        groups[record.pixel_md5].append(record.path)
    return tuple(tuple(g) for g in groups.values() if len(g) > 1)

def index_table(records: tuple[ImageRecord, ...]) -> pd.DataFrame:
    """The image index as a table, for counting and for Step 2."""
    return pd.DataFrame({
        "path"              : [r.path               for r in records],
        "asset_class"       : [r.asset_class.value  for r in records],
        "unit"              : [str(r.unit)          for r in records],
        "frame"             : [r.frame              for r in records],
        "file_md5"          : [r.file_md5           for r in records],
        "pixel_md5"         : [r.pixel_md5          for r in records],
    })

# ---------------------------------------------------------------------
# Imperative shell: the Step 1 "done when" check
# ---------------------------------------------------------------------
def main() -> None:
    telemetry               = load_telemetry()
    print("TELEMETRY:", telemetry.report.summary())
    print(telemetry.table["sub_class"].value_counts().to_string())
    records                 = build_image_index()
    table                   = index_table(records)
    print(
        "\nIMAGES:", len(records), "files,",
        table["unit"].nunique(), "units"
    )
    print(
        table.groupby("asset_class").agg(
            images=("path", "size"), units=("unit", "nunique"),
        ).to_string()
    )
    print("exact duplicate groups:", len(find_duplicates(records)))

if __name__ == "__main__":
    main()
