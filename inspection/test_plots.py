# =====================================================================
# inspection/test_plots.py: the Project A charts
# =====================================================================
# BIG PICTURE
#   A chart that crashes or silently draws nothing hides a result.
#   These tests draw each chart from a small made-up results dict
#   and check that main() skips a step whose results are missing.
#
# WHAT IT DOES
#   draw_telemetry, draw_images, draw_false_alarms on fake results;
#   main() writes PNGs only for results that exist.
#
# WHAT IT DOES NOT DO
#   It does not judge how the charts look.
#
# PROGRAMMING STYLES
#   Functional core: each draw_* is a pure results -> figure step.
# =====================================================================

import json

import matplotlib.pyplot as plt

from inspection import plots


def rows(attacks):
    return [{"attack": a, "strength": s, "items": 10,
             "detection_rate": s / 10} for a in attacks for s in (1, 2)]


A4 = {"models": {m: {"by_attack": rows(["noise", "drift", "spike"])}
                 for m in ("rf", "svm")}}
A8 = {
    "sweep": [{"detector": d, **row}
              for d in ("unit_colour", "any")
              for row in rows(["patch", "noise", "occlusion"])],
    "detectors": {d: {"false_alarm_rate": 0.01,
                      "new_units_false_alarm": 0.05}
                  for d in ("unit_colour", "type_hog", "any")},
}


def test_each_chart_draws():
    for draw, results in [(plots.draw_telemetry, A4),
                          (plots.draw_images, A8),
                          (plots.draw_false_alarms, A8)]:
        fig = draw(results)
        assert fig.axes
        plt.close(fig)


def test_main_skips_missing_results(tmp_path, monkeypatch):
    monkeypatch.setattr(plots, "A4", tmp_path / "a4.json")
    monkeypatch.setattr(plots, "A8", tmp_path / "missing.json")
    (tmp_path / "a4.json").write_text(json.dumps(A4))
    saved = plots.main(tmp_path / "plots")
    assert [p.name for p in saved] == ["a4_telemetry_detection.png"]
