# =====================================================================
# core/test_schema.py: tests for the data gate
# =====================================================================
# BIG PICTURE
#   The gate is the only door into the project, so it must refuse bad
#   data loudly and pass good data with the right names. Fake data
#   proves each rule on its own; the real-data tests prove the gate
#   gives the numbers Step 0 measured.
#
# WHAT IT DOES
#   - Fake data: names, row_id, drops, flags, sub-classes, and one
#     test per fail-fast rule (unknown class, missing column, bad
#     file name, wrong folder, wrong image shape).
#   - Real data: 10,000 rows read, 186 + 1 dropped, 9,813 kept,
#     8,018 images in 51 units, no exact duplicates.
#
# WHAT IT DOES NOT DO
#   It does not test splits or models. Real-data tests skip when
#   DATA/ is missing.
#
# PROGRAMMING STYLES
#   Negative space: most tests plant one fault and expect SchemaError.
#     A gate that passes a planted fault fails its test.
# =====================================================================

import pytest
import numpy as np
from core import schema
from core.schema import AssetClass, SchemaError, SubClass, UnitId

# ---------------------------------------------------------------------
# Telemetry, fake data
# ---------------------------------------------------------------------
def test_names_are_translated(raw_rows, write_csv):
    result                      = schema.load_telemetry(
        write_csv(raw_rows), {}
    )
    assert set(result.table["asset_class"]) == {c.value for c in AssetClass}
    for column in schema.SENSORS:
        assert column in result.table.columns

def test_row_id_is_csv_position(raw_rows, write_csv):
    result                      = schema.load_telemetry(
        write_csv(raw_rows), {}
    )
    assert result.table["row_id"].tolist() == list(range(20))

def test_blank_row_is_dropped_and_reported(raw_rows, write_csv):
    raw_rows.loc[3, "sound"]    = np.nan
    result                      = schema.load_telemetry(
        write_csv(raw_rows), {}
    )
    assert result.report.blank_rows == (3,)
    assert 3 not in set(result.table["row_id"])
    assert result.report.rows_kept == 19

def test_zero_reading_is_kept(raw_rows, write_csv):
    raw_rows.loc[5, "stench"]   = 0.0
    result                      = schema.load_telemetry(
        write_csv(raw_rows), {}
    )
    assert 5 in set(result.table["row_id"])

def test_quarantined_row_is_dropped(raw_rows, write_csv):
    result                      = schema.load_telemetry(
        write_csv(raw_rows), {7: "bad"}
    )
    assert result.report.quarantined == (7,)
    assert 7 not in set(result.table["row_id"])

def test_quarantine_of_absent_row_fails(raw_rows, write_csv):
    with pytest.raises(SchemaError, match = "not in the CSV"):
        schema.load_telemetry(write_csv(raw_rows), {999: "gone"})

def test_unknown_class_fails(raw_rows, write_csv):
    raw_rows.loc[0, "species"]  = "dragon"
    with pytest.raises(SchemaError, match = "dragon"):
        schema.load_telemetry(write_csv(raw_rows), {})

def test_missing_column_fails(raw_rows, write_csv):
    path                        = write_csv(
        raw_rows.drop(columns = ["heat"])
    )
    with pytest.raises(SchemaError, match = "heat"):
        schema.load_telemetry(path, {})

def test_flag_on_wrong_class_fails(raw_rows, write_csv):
    orc                         = raw_rows.index[raw_rows["species"] == "orc"][0]
    raw_rows.loc[orc, "magic"]  = 1
    with pytest.raises(SchemaError, match="remote_override"):
        schema.load_telemetry(write_csv(raw_rows), {})

def test_flags_are_bool_and_never_sensors(raw_rows, write_csv):
    result                      = schema.load_telemetry(
        write_csv(raw_rows), {}
    )
    assert result.table["in_motion"].dtype == bool
    for column in schema.NEVER_FEATURES:
        assert column not in schema.SENSORS

def test_subclasses_follow_the_flags(raw_rows, write_csv):
    human               = raw_rows.index[raw_rows["species"] == "human"]
    lizard              = raw_rows.index[raw_rows["species"] == "lizard"]
    raw_rows.loc[human[:2], "magic"]    = 0
    raw_rows.loc[lizard[:2], "flight"]  = 1
    table               = schema.load_telemetry(write_csv(raw_rows), {}).table
    counts              = table["sub_class"].value_counts()
    assert set(counts.index) == {s.value for s in SubClass}
    assert counts[SubClass.ROBOT_ARM_NORMAL] == 2
    assert counts[SubClass.AGV_MOVING] == 2

# ---------------------------------------------------------------------
# Images, fake data
# ---------------------------------------------------------------------

def test_image_name_gives_unit_and_frame():
    unit, frame             = schema.parse_image_name("orc_D090.png", "orc")
    assert unit == UnitId(AssetClass.CNC, "D")
    assert str(unit) == "CNC-D"
    assert frame == 90

def test_drone_folder_spelling_is_translated():
    unit, _                 = schema.parse_image_name(
        "wingedrat_A001.png", "wingedrat"
    )
    assert str(unit) == "DRN-A"

@pytest.mark.parametrize("name", [
    "orc_d090.png",
    "orc_D90.png",
    "orc_D090.jpg",
    "Thumbs.db",
])
def test_bad_image_name_fails(name):
    with pytest.raises(SchemaError, match="bad image file name"):
        schema.parse_image_name(name, "orc")

def test_image_in_wrong_folder_fails():
    with pytest.raises(SchemaError, match="wrong folder"):
        schema.parse_image_name("orc_D090.png", "human")

def test_unknown_image_folder_fails(write_images):
    root                    = write_images(["dragon/dragon_A001.png"])
    with pytest.raises(SchemaError, match="unknown"):
        schema.build_image_index(root)

def test_index_records_every_image(write_images):
    root                    = write_images([
        "orc/orc_A001.png", "orc/orc_A002.png", "wingedrat/wingedrat_D010.png",
    ])
    records                 = schema.build_image_index(root)
    assert [str(r.unit) for r in records] == [
        "CNC-A", "CNC-A", "DRN-D",
    ]
    assert all(len(r.pixel_md5) == 32 for r in records)
    assert schema.find_duplicates(records) == ()

def test_wrong_image_shape_fails(write_images):
    root                = write_images(["orc/orc_A001.png"], shape=(64, 64, 3))
    with pytest.raises(SchemaError, match="expected"):
        schema.build_image_index(root)

def test_duplicate_pixels_are_reported(write_images):
    root                        = write_images(["orc/orc_A001.png"])
    copy                        = root / "orc" / "orc_A002.png"
    copy.write_bytes((root / "orc" / "orc_A001.png").read_bytes())
    groups                      = schema.find_duplicates(
        schema.build_image_index(root)
    )
    assert groups == (("orc/orc_A001.png", "orc/orc_A002.png"),)

# ---------------------------------------------------------------------
# Real data: the numbers Step 0 measured
# ---------------------------------------------------------------------

def test_real_gate_counts(real_telemetry):
    report                      = real_telemetry.report
    assert report.rows_read == 10_000
    assert len(report.blank_rows) == 186
    assert report.quarantined == (8306,)
    assert report.rows_kept == 10_000 - 186 - 1
    assert not real_telemetry.table[list(schema.SENSORS)].isna().any(
        axis=None
    )

def test_real_subclass_counts(real_telemetry):
    counts                      = real_telemetry.table["sub_class"].value_counts()
    assert len(counts) == 7
    assert counts[SubClass.ROBOT_ARM_OVERRIDE] == 492

def test_real_image_index(real_index):
    table                       = schema.index_table(real_index)
    assert len(table) == 8018
    assert table["unit"].nunique() == 51
    per_class = table.groupby("asset_class").size().to_dict()
    assert per_class == {
        "agv": 1504, "cnc": 1383, "drone": 585,
        "plc": 1326, "robot_arm": 3220,
    }
    assert schema.find_duplicates(real_index) == ()
