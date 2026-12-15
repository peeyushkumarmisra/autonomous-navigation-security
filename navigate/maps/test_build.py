"""
test_build.py
What:  Proves that the one command of step B1 writes everything it promises.
Core:  none
Shell: the test writes to pytest's tmp_path, never to MAPS/ or PLOTS/
"""

from itertools import product

from navigate.maps import build
from navigate.params import load_map_params

PARAMS = load_map_params()
ALL_MAPS = list(product(PARAMS.styles, PARAMS.sizes, PARAMS.seeds))


def test_build_writes_every_map_and_the_picture(tmp_path, monkeypatch):
    """Purpose: the one command of this step does everything it promises."""
    monkeypatch.setattr(build, "MAPS_DIR", tmp_path / "MAPS")
    monkeypatch.setattr(build, "PREVIEW_FILE", tmp_path / "PLOTS" / "b1_maps.png")
    build.main()
    names = {path.name for path in (tmp_path / "MAPS").iterdir()}
    stems = [build.map_name(*key) for key in ALL_MAPS]
    assert names == {stem + ending for stem in stems for ending in (".pgm", ".yaml")}
    assert (tmp_path / "PLOTS" / "b1_maps.png").stat().st_size > 0
