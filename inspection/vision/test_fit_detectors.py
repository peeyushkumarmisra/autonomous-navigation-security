# =====================================================================
# inspection/vision/test_fit_detectors.py: the A6 shell
# =====================================================================
# BIG PICTURE
#   The A6 shell sets every alarm line from clean validation images.
#   This test checks, on the fake set, that the budget holds on
#   validation, that new units have no unit baseline, and that the
#   detectors and DEC are saved.
#
# WHAT IT DOES
#   Reads the A6 results produced by the fake_models fixture.
#
# WHAT IT DOES NOT DO
#   It does not check the real false-alarm numbers (see
#   RESULTS/a6_detectors.md).
#
# PROGRAMMING STYLES
#   Negative space: no unit-check score for a new unit, ever.
# =====================================================================

import numpy as np

from inspection.vision.ids import Detector


def test_a6_shell_on_fake_images(fake_models):
    results = fake_models.a6
    assert set(results["detectors"]) == {d.value for d in Detector}
    for row in results["detectors"].values():
        assert row["val_false_alarm"] <= 0.01 + 1e-9
    unit = results["detectors"]["unit_colour"]
    assert unit["new_units_checked"] == 0.0
    assert np.isnan(unit["new_units_false_alarm"])
    assert (fake_models.folder / "detectors.joblib").is_file()
    assert (fake_models.folder / "dec.pt").is_file()
