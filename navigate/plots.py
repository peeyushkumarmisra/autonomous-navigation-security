"""
plots.py
What:  Draws the results of the comparison. Colour shows the family (search, table, neural); within
       a family, the second planner is dashed or hollow.
Core:  every function; each returns a Figure and saves nothing
Shell: none
"""

import matplotlib
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.colors import LinearSegmentedColormap, ListedColormap
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from matplotlib.ticker import MaxNLocator, PercentFormatter

from navigate.compare import TABLES, Grade, Outcome, Planner, Trial
from navigate.maps.build import LEGEND, to_colours
from navigate.maps.grid_map import GridMap
from navigate.params import ChartParams
from navigate.report import NAMES, TRIALS, exit_shares, mean_scores

INK, SOFT_INK, LINE_INK, PAPER = "#191919", "#666666", "#E4E4E4", "#FFFFFF"
SEARCH_BLUE, TABLE_ORANGE, NEURAL_GREEN = "#257DE0", "#F47230", "#00B894"
LOOKS = {
    Planner.BEST_ORDER: (SEARCH_BLUE, "-"),
    Planner.NEAREST_FIRST: (SEARCH_BLUE, "--"),
    Planner.TABLE_Q: (TABLE_ORANGE, "-"),
    Planner.TABLE_SARSA: (TABLE_ORANGE, "--"),
    Planner.DEEP_Q: (NEURAL_GREEN, "-"),
    Planner.DEEP_SARSA: (NEURAL_GREEN, "--"),
}
FILLS = {Planner.TABLE_Q: TABLE_ORANGE, Planner.TABLE_SARSA: PAPER}
BLUES = LinearSegmentedColormap.from_list("blues", ["#F1F6FD", "#86B6EF", "#104281"])
STYLE = {
    "text.color": INK,
    "axes.labelcolor": SOFT_INK,
    "axes.edgecolor": LINE_INK,
    "axes.titlesize": "medium",
    "axes.titlelocation": "left",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.color": SOFT_INK,
    "ytick.color": SOFT_INK,
    "figure.facecolor": PAPER,
}
styled = matplotlib.rc_context(STYLE)

CELL_MIDDLE = 0.5
BLUES_TURN_DARK = 0.55
BAR_WIDTH = 0.4
DOT_PT, EDGE = 9, 0.04
MAP_FADE, DRIFT = 0.45, 0.25
PANELS_PER_ROW = 3


def draw_shares(axis: Axes, shares: pd.DataFrame, title: str) -> None:
    """
    Purpose:    A table you can read by colour: dark is close to 100%.
    Input:      axis, Axes to draw on.
                shares, DataFrame of shares, 1.0 = 100%.
                title, str.
    Output:     None. Draws on axis.
    Complexity: O(cells) time, O(cells) memory.
    Hazards:    Expects values from 0 to 1; colours stop there.
    """
    values = shares.to_numpy()
    axis.pcolormesh(values[::-1], cmap=BLUES, vmin=0, vmax=1, edgecolors=PAPER, linewidth=2)
    rows, cols = values.shape
    for (row, col), value in np.ndenumerate(values):
        ink = PAPER if value > BLUES_TURN_DARK else INK
        spot = (col + CELL_MIDDLE, rows - 1 - row + CELL_MIDDLE)
        axis.text(*spot, f"{value:.0%}", ha="center", va="center", color=ink)
    axis.set_xticks(np.arange(cols) + CELL_MIDDLE, shares.columns)
    axis.set_yticks(np.arange(rows) + CELL_MIDDLE, shares.index[::-1])
    axis.tick_params(length=0)
    axis.spines[:].set_visible(False)
    axis.set_title(title)


@styled
def score_chart(table: pd.DataFrame, look: ChartParams) -> Figure:
    """
    Purpose:    The main result in one look: who keeps up as the map grows?
    Input:      table, from to_table.
                look, ChartParams.
    Output:     Figure, one panel per map style.
    Complexity: O(rows) time, O(rows) memory.
    Hazards:    Only fair for outcomes that went through on_shared_maps.
    """
    scores = mean_scores(table, Trial.HOME)
    styles = list(scores.columns.levels[0])[::-1]
    shape = (look.panel_inches * (len(styles) + 1), look.row_inches * (len(scores) + 2))
    figure = Figure(figsize=shape, layout="constrained")
    (axes,) = figure.subplots(1, len(styles), sharey=True, squeeze=False)
    for axis, style in zip(axes, styles, strict=True):
        panel = scores[style].rename(columns=lambda size: f"{size}x{size}")
        draw_shares(axis, panel, style.capitalize())
    figure.suptitle("Score on the map they practised on (100% = best possible trip)")
    return figure


@styled
def change_chart(table: pd.DataFrame, look: ChartParams) -> Figure:
    """
    Purpose:    Shows what happens when the world is not the one they practised on.
    Input:      table, from to_table.
                look, ChartParams.
    Output:     Figure, one panel per map style.
    Complexity: O(rows) time, O(rows) memory.
    Hazards:    Averages over all sizes that ran.
    """
    shares = exit_shares(table)
    styles = list(shares.columns.levels[0])[::-1]
    shape = (look.panel_inches * (len(styles) + 1), look.row_inches * (len(shares) + 2))
    figure = Figure(figsize=shape, layout="constrained")
    (axes,) = figure.subplots(1, len(styles), sharey=True, squeeze=False)
    for axis, style in zip(axes, styles, strict=True):
        panel = shares[style].rename(columns=lambda trial: TRIALS[Trial(trial)])
        draw_shares(axis, panel, style.capitalize())
    figure.suptitle("Trips that reach the exit when something changes after practice")
    return figure


@styled
def learning_chart(outcomes: list[Outcome], look: ChartParams) -> Figure:
    """
    Purpose:    Shows how fast each learner gets good, and where it stops.
    Input:      outcomes, list of Outcomes.
                look, ChartParams.
    Output:     Figure, styles down, sizes across. Episodes are shown as a share of the practice,
                because tables and networks play different numbers of them.
    Complexity: O(outcomes * points) time and memory.
    Hazards:    Scores during practice include random moves, so they end below the final score.
    """
    learners = [outcome for outcome in outcomes if outcome.curve]
    styles = sorted({outcome.job.style for outcome in learners}, reverse=True)
    sizes = sorted({outcome.job.size for outcome in learners})
    shape = (look.panel_inches * len(sizes), look.panel_inches * len(styles))
    figure = Figure(figsize=shape, layout="constrained")
    axes = figure.subplots(len(styles), len(sizes), sharex=True, sharey=True, squeeze=False)
    shared = np.linspace(0, 1, max(len(outcome.curve) for outcome in learners))
    seen = [planner for planner in LOOKS if any(o.job.planner is planner for o in learners)]
    for row, style in enumerate(styles):
        for col, size in enumerate(sizes):
            axis = axes[row, col]
            for planner in seen:
                wanted = (planner, style, size)
                lines = [
                    np.interp(shared, np.linspace(0, 1, len(o.curve)), o.curve)
                    / o.grades[0].best_reward
                    for o in learners
                    if (o.job.planner, o.job.style, o.job.size) == wanted
                ]
                if lines:
                    colour, dash = LOOKS[planner]
                    mean = np.mean(lines, axis=0)
                    axis.plot(shared, mean, dash, color=colour, linewidth=look.line_pt)
            axis.set(title=f"{style.capitalize()}, {size}x{size}", xlim=(0, 1), ylim=(-1, 1))
            axis.grid(axis="y", color=LINE_INK)
            axis.xaxis.set_major_formatter(PercentFormatter(1))
            axis.yaxis.set_major_formatter(PercentFormatter(1))
    handles = [
        Line2D([], [], color=LOOKS[p][0], linestyle=LOOKS[p][1], linewidth=look.line_pt)
        for p in seen
    ]
    names = [NAMES[planner] for planner in seen]
    figure.legend(handles, names, loc="outside lower center", ncols=len(seen), frameon=False)
    for axis in axes[-1]:
        axis.set_xlabel("Share of the practice")
    figure.suptitle("Score while practising (100% = best possible trip; below -100% is cut off)")
    return figure


@styled
def legacy_chart(table: pd.DataFrame, look: ChartParams) -> Figure:
    """
    Purpose:    Checks the legacy claim on many maps: does Q-learning visit all machines and SARSA
                skip some?
    Input:      table, from to_table.
                look, ChartParams.
    Output:     Figure, one panel per map style, smallest maps only.
    Complexity: O(rows) time, O(rows) memory.
    Hazards:    none.
    """
    smallest = (table["size"] == table["size"].min()) & (table["trial"] == Trial.HOME.value)
    chosen = table[smallest & table["planner"].isin([planner.value for planner in TABLES])]
    styles = sorted(chosen["style"].unique(), reverse=True)
    machines = np.arange(chosen["machines"].min(), chosen["machines"].max() + 1)
    figure = Figure(
        figsize=(look.panel_inches * len(styles), look.panel_inches), layout="constrained"
    )
    (axes,) = figure.subplots(1, len(styles), sharey=True, squeeze=False)
    for axis, style in zip(axes, styles, strict=True):
        for side, planner in enumerate(TABLES):
            mine = chosen[(chosen["style"] == style) & (chosen["planner"] == planner.value)]
            counts = [int((mine["machines"] == number).sum()) for number in machines]
            spots = machines + (side - CELL_MIDDLE) * BAR_WIDTH
            colours = {"facecolor": FILLS[planner], "edgecolor": TABLE_ORANGE}
            bars = axis.bar(spots, counts, BAR_WIDTH, label=NAMES[planner], **colours)
            axis.bar_label(bars, [count or "" for count in counts], color=INK)
        axis.set(title=style.capitalize(), xlabel="Machines visited", xticks=machines)
        axis.yaxis.set_major_locator(MaxNLocator(integer=True))
        axis.grid(axis="y", color=LINE_INK)
        axis.set_axisbelow(True)
    figure.axes[0].set_ylabel("Trainings")
    handles, names = figure.axes[0].get_legend_handles_labels()
    figure.legend(handles, names, loc="outside lower center", ncols=len(names), frameon=False)
    figure.suptitle("Deep scan or quick scan? Table learners on 10x10")
    return figure


@styled
def knob_chart(knobs: list[dict], look: ChartParams) -> Figure:
    """
    Purpose:    Shows which single number makes a learner visit every machine, or stop doing so.
    Input:      knobs, rows from run_knobs.
                look, ChartParams.
    Output:     Figure, one row per knob, one dot per learner.
    Complexity: O(rows) time, O(rows) memory.
    Hazards:    none.
    """
    names = list(dict.fromkeys(row["knob"] for row in knobs))
    shape = (look.panel_inches * 2, look.row_inches * (len(names) + 3))
    figure = Figure(figsize=shape, layout="constrained")
    axis = figure.subplots()
    for planner in TABLES:
        mine = {row["knob"]: row for row in knobs if row["planner"] == planner.value}
        shares = [
            np.mean(np.array(mine[name]["machines"]) == mine[name]["all_machines"])
            for name in names
        ]
        dots = {"markerfacecolor": FILLS[planner], "markersize": DOT_PT}
        axis.plot(shares, names, "o", color=TABLE_ORANGE, label=NAMES[planner], **dots)
    axis.invert_yaxis()
    axis.set_xlim(-EDGE, 1 + EDGE)
    axis.xaxis.set_major_formatter(PercentFormatter(1))
    axis.grid(color=LINE_INK)
    axis.set_axisbelow(True)
    axis.tick_params(length=0)
    axis.set_xlabel("Trainings that visit every machine")
    figure.legend(loc="outside lower center", ncols=len(TABLES), frameon=False)
    figure.suptitle("One change at a time, 10x10 corridors")
    return figure


def draw_route(axis: Axes, grid: GridMap, grade: Grade, title: str, look: ChartParams) -> None:
    """
    Purpose:    One trip on its map. The line shifts a little with time, so a walk back over the
                same cells stays visible.
    Input:      axis, Axes to draw on.
                grid, GridMap the trip was made on.
                grade, Grade with the route.
                title, str.
                look, ChartParams.
    Output:     None. Draws on axis.
    Complexity: O(size^2 + moves) time and memory.
    Hazards:    none.
    """
    colours = ListedColormap(list(LEGEND.values()))
    image = to_colours(grid)[::-1]
    axis.pcolormesh(image, cmap=colours, vmin=0, vmax=len(LEGEND) - 1, alpha=MAP_FADE)
    for asset in grid.assets:
        corner = (asset.cell.col, grid.size - 1 - asset.cell.row)
        axis.add_patch(Rectangle(corner, 1, 1, color=LEGEND["asset"]))
    rows, cols = np.array(grade.route).T
    shift = np.linspace(-DRIFT, DRIFT, len(rows)) + CELL_MIDDLE
    axis.plot(cols + shift, grid.size - 1 - rows + shift, color=INK, linewidth=look.line_pt / 2)
    axis.set(title=title, aspect="equal", xticks=[], yticks=[])
    axis.spines[:].set_visible(False)


@styled
def route_chart(trips: list[tuple[str, GridMap, Grade]], look: ChartParams) -> Figure:
    """
    Purpose:    Puts the planners' trips on one map next to each other.
    Input:      trips, (name, GridMap, Grade) per panel.
                look, ChartParams.
    Output:     Figure, three panels per row.
    Complexity: O(trips * (size^2 + moves)) time and memory.
    Hazards:    none.
    """
    cols = min(PANELS_PER_ROW, len(trips))
    rows = -(-len(trips) // cols)
    figure = Figure(
        figsize=(cols * look.panel_inches, rows * look.panel_inches), layout="constrained"
    )
    axes = list(figure.subplots(rows, cols, squeeze=False).flat)
    for axis in axes:
        axis.axis("off")
    for axis, (name, grid, item) in zip(axes, trips, strict=False):
        axis.axis("on")
        detail = f"{item.machines} of {item.all_machines} machines, {item.moves} moves"
        draw_route(axis, grid, item, f"{name}, {item.score:.0%}\n{detail}", look)
    fades = {name: MAP_FADE for name in LEGEND} | {"asset": 1}
    handles = [Patch(color=LEGEND[name], alpha=fades[name], label=name) for name in LEGEND]
    figure.legend(handles=handles, loc="outside lower center", ncols=len(LEGEND), frameon=False)
    return figure
