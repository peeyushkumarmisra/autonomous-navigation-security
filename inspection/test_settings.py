# =====================================================================
# inspection/test_settings.py: tests for inspection/settings.py
# =====================================================================
# BIG PICTURE
#   Every Group A step reads these settings. A broken one would show
#   up much later as a strange score, so each contract is broken on
#   purpose here and must be refused at once.
#
# WHAT IT DOES
#   Checks the defaults match the plan, that settings are frozen,
#   and that each class refuses impossible values.
#
# WHAT IT DOES NOT DO
#   It reads no data and runs no model.
#
# PROGRAMMING STYLES
#   Design by contract: one "refused" test per settings class.
# =====================================================================

import dataclasses

import pytest

from inspection import settings


def test_attack_order_follows_the_plan():
    assert list(settings.TELEMETRY_ATTACKS.strengths) == [
        "noise", "drift", "freeze", "spike", "missing",
    ]
    assert settings.CAMERA_ATTACKS.strengths["patch"] == (
        1.0, 2.0, 4.0, 8.0,
    )


def test_bar_is_the_step0_bar():
    assert settings.BAR == settings.Bar(0.8, 0.9, 0.8, 0.10)


def test_settings_are_frozen():
    with pytest.raises(dataclasses.FrozenInstanceError):
        settings.ENCODER.epochs = 1


@pytest.mark.parametrize("make", [
    lambda: settings.TelemetryAttackConfig(attack_share=1.0),
    lambda: settings.TelemetryAttackConfig(episode_min=0),
    lambda: settings.TelemetryAttackConfig(episode_max=50),
    lambda: settings.TelemetryAttackConfig(strengths={}),
    lambda: settings.FeatureConfig(type_pca=1),
    lambda: settings.EncoderConfig(temperature=0.0),
    lambda: settings.DecConfig(clusters=1),
    lambda: settings.DetectorConfig(false_alarm=0.0),
    lambda: settings.CameraAttackConfig(replay_window=0),
])
def test_impossible_settings_are_refused(make):
    with pytest.raises(ValueError):
        make()
