# =====================================================================
# core/test_config.py: tests for core/config.py
# =====================================================================
# BIG PICTURE
#   Every file trusts config. These tests prove that the paths point
#   inside this project and that a broken setting is refused at once,
#   before it can turn into a strange score three steps later.
#
# WHAT IT DOES
#   Checks the root, the folder names, the seed, and the contracts in
#   SplitConfig, TelemetryModelConfig and RejectConfig.
#
# WHAT IT DOES NOT DO
#   It does not need DATA/. It never reads or writes a file.
#
# PROGRAMMING STYLES
#   Design by contract: each "raises" test plants one bad setting and
#     expects the settings class to refuse it.
# =====================================================================

import pytest
import dataclasses
from core import config

def test_root_holds_core_folder():
    # The root is found from config.py itself; core/ must sit in it.
    assert (config.PROJECT_ROOT / "core" / "config.py").is_file()

def test_output_folders_live_in_project():
    for folder in (config.DATA_DIR, config.MODELS_DIR,
                   config.RESULTS_DIR, config.PLOTS_DIR):
        assert folder.parent == config.PROJECT_ROOT

def test_seed_and_shape_are_fixed():
    assert config.SEED == 42
    assert config.IMAGE_SHAPE == (80, 80, 3)

def test_quarantine_names_row_8306_with_reason():
    assert 8306 in config.QUARANTINE_ROWS
    assert "0.5" in config.QUARANTINE_ROWS[8306]

def test_settings_are_frozen():
    with pytest.raises(dataclasses.FrozenInstanceError):
        config.SPLITS.val_frac = 0.4

@pytest.mark.parametrize(
    "kwargs", [
        {"val_frac"     : 0.0},
        {"test_frac"    : 0.6},
        {"val_frac"     : 0.3 , "test_frac": 0.3},
        {"min_block_frames": 2},
        {"gap_frames"   : -1},
    ]
)
def test_bad_split_settings_are_refused(kwargs):
    with pytest.raises(ValueError):
        config.SplitConfig(**kwargs)

def test_bad_model_settings_are_refused():
    with pytest.raises(ValueError):
        config.TelemetryModelConfig(svm_c=0.0)

@pytest.mark.parametrize(
    "kwargs", [
        {"target_rate"      : 0.0},
        {"target_rate"      : 0.7},
        {"calibration_bins" : 1},
    ]
)
def test_bad_reject_settings_are_refused(kwargs):
    with pytest.raises(ValueError):
        config.RejectConfig(**kwargs)
