"""
build.py
What:  Builds every map that params.yaml asks for and one picture of them all.
Core:  map_name, to_colours
Shell: draw_preview, main
"""

import logging
from itertools import product
from pathlib import Path

import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.figure import Figure
from matplotlib.patches import Patch

from core.config import PLOTS_DIR, PROJECT_ROOT
from navigate.maps.generate import MapStyle, generate_map
from navigate.maps.grid_map import GridMap
from navigate.maps.mapfile import load_map, save_map
from navigate.params import MapParams, load_map_params

MAPS_DIR = PROJECT_ROOT / "MAPS"
PREVIEW_FILE = PLOTS_DIR / "b1_maps.png"
LEGEND = {
    "wall": "#808080",
    "floor": "#FFD700",
    "asset": "#FF9100",
    "entry": "#FF0000",
    "exit": "#00C000",
}
CODES = {name: code for code, name in enumerate(LEGEND)}

log = logging.getLogger(__name__)


def map_name(style: MapStyle, size: int, seed: int) -> str:
    """
    Purpose:    One naming rule, so later steps find a map by its style, size and seed.
    Input:      style, MapStyle.
                size, int, cells per side.
                seed, int.
    Output:     str, for example "corridors_10_s0".
    Complexity: O(1) time, O(1) memory.
    Hazards:    none.
    """
    return f"{style}_{size}_s{seed}"


def to_colours(grid: GridMap) -> np.ndarray:
    """
    Purpose:    Gives each cell the number of its legend colour.
    Input:      grid, GridMap.
    Output:     (size, size) int, an index into LEGEND.
    Complexity: O(size^2) time, O(size^2) memory.
    Hazards:    none.
    """
    codes = np.where(grid.free, CODES["floor"], CODES["wall"])
    for asset in grid.assets:
        codes[asset.cell] = CODES["asset"]
    codes[grid.entry], codes[grid.exit] = CODES["entry"], CODES["exit"]
    return codes


def draw_preview(grids: dict[str, GridMap], path: Path, params: MapParams) -> None:
    """
    Purpose:    Lets me check all maps by eye: one row per style and size, one column per seed.
    Input:      grids, GridMaps keyed by map_name, seeds running fastest.
                path, Path of the PNG.
                params, MapParams.
    Output:     None. Writes the PNG.
    Complexity: O(maps * size^2) time and memory.
    Hazards:    Overwrites the old picture. OSError when the disk refuses.
    """
    rows, cols = len(params.styles) * len(params.sizes), len(params.seeds)
    shape = (cols * params.preview_inches, rows * params.preview_inches)
    figure = Figure(figsize=shape, layout="constrained")
    axes = figure.subplots(rows, cols, squeeze=False)
    colours = ListedColormap(list(LEGEND.values()))
    style = {"edgecolors": "black", "linewidth": params.preview_line_pt}
    for axis, (name, grid) in zip(axes.flat, grids.items(), strict=True):
        image = to_colours(grid)[::-1]
        axis.pcolormesh(image, cmap=colours, vmin=0, vmax=len(LEGEND) - 1, **style)
        axis.set(title=name, aspect="equal", xticks=[], yticks=[])
    handles = [Patch(color=colour, label=name) for name, colour in LEGEND.items()]
    figure.legend(handles=handles, loc="outside lower center", ncols=len(handles), frameon=False)
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=params.preview_dpi)


def main() -> None:
    """
    Purpose:    Step B1 in one command. Each map is read back from disk before it counts.
    Input:      none; reads params.yaml.
    Output:     None. Writes MAPS/ and PLOTS/b1_maps.png.
    Complexity: O(maps * (size^4 + (size * k)^2)) time, k = pixels per cell.
    Hazards:    MapError when params.yaml asks for an impossible map.
    """
    params = load_map_params()
    grids = {}
    for style, size, seed in product(params.styles, params.sizes, params.seeds):
        name = map_name(style, size, seed)
        grid = generate_map(style, size, seed, params.open_fraction, params.roster)
        grids[name] = load_map(save_map(grid, MAPS_DIR, name, params))
        log.info("%s: %d floor cells, %d assets", name, grid.free.sum(), len(grid.assets))
    draw_preview(grids, PREVIEW_FILE, params)
    log.info("saved %d maps to %s and a picture to %s", len(grids), MAPS_DIR, PREVIEW_FILE)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
