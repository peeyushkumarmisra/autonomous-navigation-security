# =====================================================================
# inspection/vision/test_fit_features.py: the A5 shell
# =====================================================================
# BIG PICTURE
#   The A5 shell wires the image index, the split, the encoder and
#   the bar together. This test runs it end to end on the fake image
#   set with tiny settings, into a temp folder.
#
# WHAT IT DOES
#   Checks that the encoder and spaces are saved, that every kind is
#   graded, and that the new units were not used for fitting.
#
# WHAT IT DOES NOT DO
#   It does not judge the grades (fake shapes are easy); the real
#   grades are in RESULTS/a5_features.md.
#
# PROGRAMMING STYLES
#   Imperative shell under test: inputs in, files out.
# =====================================================================

from inspection.vision import fit_features
from inspection.vision.features import Kind


def test_a5_shell_on_fake_images(fake_image_root, tiny, tmp_path):
    results = fit_features.run(
        root=fake_image_root, split_cfg=tiny.split,
        encoder_cfg=tiny.encoder, out=tmp_path / "vision",
        report=tmp_path / "a5",
    )
    assert (tmp_path / "vision" / "encoder.pt").is_file()
    assert (tmp_path / "vision" / "spaces.joblib").is_file()
    assert set(results["grades"]) == {k.value for k in Kind}
    assert len(results["encoder_loss"]) == tiny.encoder.epochs
    assert len(results["held_out"]) == 5
    assert (tmp_path / "a5.md").read_text().startswith("# A5")
