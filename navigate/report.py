"""
report.py
What:  Turns the outcomes of the comparison into tables and a written report. Charts and the viewer
       use the same tables, so they can't disagree.
Core:  on_shared_maps, to_table, mean_scores, exit_shares, full_visits, first_break, effort,
       settling, write_report
Shell: none
"""

import pandas as pd

from navigate.compare import TABLES, Outcome, Planner, Trial
from navigate.params import Params

NAMES = {
    Planner.BEST_ORDER: "Best order (exact)",
    Planner.NEAREST_FIRST: "Nearest first (A*)",
    Planner.TABLE_Q: "Q-learning, table",
    Planner.TABLE_SARSA: "SARSA, table",
    Planner.DEEP_Q: "Q-learning, neural",
    Planner.DEEP_SARSA: "SARSA, neural",
}
TRIALS = {Trial.HOME: "Known map", Trial.BLOCKED: "One cell blocked", Trial.UNSEEN: "Unseen map"}


def on_shared_maps(outcomes: list[Outcome]) -> list[Outcome]:
    """
    Purpose:    Keeps the maps that every planner practised on. The slow neural learners run on
                fewer maps, and an average over easier maps would look like a better planner.
    Input:      outcomes, list of Outcomes.
    Output:     new list, same order.
    Complexity: O(outcomes) time, O(outcomes) memory.
    Hazards:    none.
    """
    seeds: dict[Planner, set[int]] = {}
    for outcome in outcomes:
        seeds.setdefault(outcome.job.planner, set()).add(outcome.job.map_seed)
    shared = set.intersection(*seeds.values())
    return [outcome for outcome in outcomes if outcome.job.map_seed in shared]


def to_table(outcomes: list[Outcome]) -> pd.DataFrame:
    """
    Purpose:    One row per graded trip, the base of every table and chart.
    Input:      outcomes, list of Outcomes.
    Output:     DataFrame. full is True when every machine was visited and the robot got out.
    Complexity: O(trips) time, O(trips) memory.
    Hazards:    none.
    """
    rows = []
    for outcome in outcomes:
        job = outcome.job
        for item in outcome.grades:
            rows.append(
                {
                    "planner": job.planner.value,
                    "style": job.style.value,
                    "size": job.size,
                    "map_seed": job.map_seed,
                    "learner_seed": job.learner_seed,
                    "trial": item.trial.value,
                    "tested_on": item.tested_on,
                    "reward": item.reward,
                    "score": item.score,
                    "machines": item.machines,
                    "moves": item.moves,
                    "extra_moves": item.moves - item.best_moves,
                    "bumps": item.bumps,
                    "finished": item.ending == "exit",
                    "full": item.ending == "exit" and item.machines == item.all_machines,
                    "train_seconds": outcome.train_seconds,
                    "practice_moves": outcome.practice_moves,
                    "episodes": outcome.episodes,
                    "settled": outcome.settled,
                }
            )
    return pd.DataFrame(rows)


def exit_shares(table: pd.DataFrame) -> pd.DataFrame:
    """
    Purpose:    How often a planner gets out at all, the first thing that fails when the world
                changes.
    Input:      table, from to_table.
    Output:     DataFrame, planners down, (style, trial) across, 1.0 = every trip.
    Complexity: O(rows) time, O(rows) memory.
    Hazards:    Says nothing about machines that were skipped on the way.
    """
    shares = table.pivot_table(index="planner", columns=["style", "trial"], values="finished")
    styles = shares.columns.levels[0]
    return in_order(shares[[(style, trial.value) for style in styles for trial in TRIALS]])


def in_order(frame: pd.DataFrame) -> pd.DataFrame:
    """
    Purpose:    Lists planners in the same order everywhere, with readable names.
    Input:      frame, DataFrame with planner values as its index.
    Output:     new DataFrame.
    Complexity: O(rows) time, O(rows) memory.
    Hazards:    Planners that didn't run are left out.
    """
    present = [planner for planner in Planner if planner.value in frame.index]
    ordered = frame.loc[[planner.value for planner in present]]
    return ordered.set_axis([NAMES[planner] for planner in present])


def mean_scores(table: pd.DataFrame, trial: Trial) -> pd.DataFrame:
    """
    Purpose:    The main result: average score per planner, style and size.
    Input:      table, from to_table.
                trial, Trial.
    Output:     DataFrame, planners down, (style, size) across, 1.0 = best possible.
    Complexity: O(rows) time, O(rows) memory.
    Hazards:    An average hides bad luck on single maps; the trips file has them all.
    """
    chosen = table[table["trial"] == trial.value]
    return in_order(chosen.pivot_table(index="planner", columns=["style", "size"], values="score"))


def full_visits(table: pd.DataFrame) -> pd.DataFrame:
    """
    Purpose:    Checks the legacy claim: Q-learning makes the deep scan, SARSA the quick one.
    Input:      table, from to_table.
    Output:     DataFrame: for each style and table learner on the smallest maps, how many
                trainings there were, how many visit every machine, and the average score.
    Complexity: O(rows) time, O(rows) memory.
    Hazards:    none.
    """
    tables = [planner.value for planner in TABLES]
    smallest = table["size"] == table["size"].min()
    chosen = table[smallest & (table["trial"] == Trial.HOME.value) & table["planner"].isin(tables)]
    groups = chosen.groupby(["style", "planner"])
    return pd.DataFrame(
        {
            "trainings": groups.size(),
            "full visits": groups["full"].sum(),
            "machines": groups["machines"].mean(),
            "reward": groups["reward"].mean(),
        }
    ).reset_index()


def first_break(table: pd.DataFrame, limit: float) -> pd.DataFrame:
    """
    Purpose:    Answers "which planner breaks first?".
    Input:      table, from to_table.
                limit, float, the lowest score that still counts as working.
    Output:     DataFrame, planners down, styles across: the smallest size that fell below limit,
                or "never".
    Complexity: O(rows) time, O(rows) memory.
    Hazards:    none.
    """
    scores = mean_scores(table, Trial.HOME)
    broken = {
        style: [
            next((f"{size}x{size}" for size, score in row.items() if score < limit), "never")
            for _, row in scores[style].iterrows()
        ]
        for style in scores.columns.levels[0]
    }
    return pd.DataFrame(broken, index=scores.index)


def markdown(frame: pd.DataFrame, corner: str) -> str:
    """
    Purpose:    Writes a table that GitHub can show.
    Input:      frame, DataFrame of ready-made text or numbers.
                corner, str, heading of the first column.
    Output:     str.
    Complexity: O(cells) time, O(cells) memory.
    Hazards:    none.
    """
    heads = [" ".join(map(str, head)) if isinstance(head, tuple) else head for head in frame]
    lines = [[corner, *heads], ["---"] * (len(heads) + 1)]
    lines += [[name, *row] for name, row in zip(frame.index, frame.to_numpy(), strict=True)]
    return "\n".join(f"| {' | '.join(map(str, line))} |" for line in lines)


def effort(table: pd.DataFrame) -> pd.DataFrame:
    """
    Purpose:    What each planner costs before it can be used.
    Input:      table, from to_table.
    Output:     DataFrame, planners down, sizes across: "seconds (million practice moves)".
    Complexity: O(rows) time, O(rows) memory.
    Hazards:    Seconds depend on the computer; practice moves don't.
    """
    home = table[table["trial"] == Trial.HOME.value]
    means = home.groupby(["planner", "size"])[["train_seconds", "practice_moves"]].mean()
    text = [
        (
            "no practice"
            if row.practice_moves == 0
            else f"{row.train_seconds:.1f} s ({row.practice_moves / 1e6:.2f} M moves)"
        )
        for row in means.itertuples()
    ]
    return in_order(pd.Series(text, index=means.index).unstack("size"))


def settling(table: pd.DataFrame) -> pd.DataFrame:
    """
    Purpose:    How long a learner keeps changing before it stays near its final score.
    Input:      table, from to_table.
    Output:     DataFrame, learners down, (style, size) across: "settled of all" episodes.
    Complexity: O(rows) time, O(rows) memory.
    Hazards:    Settling early isn't a success: a learner can settle on a bad plan.
    """
    learners = table[(table["trial"] == Trial.HOME.value) & (table["practice_moves"] > 0)]
    means = learners.groupby(["planner", "style", "size"])[["settled", "episodes"]].mean()
    text = [f"{row.settled:,.0f} of {row.episodes:,.0f}" for row in means.itertuples()]
    return in_order(pd.Series(text, index=means.index).unstack(["style", "size"]))


def write_report(outcomes: list[Outcome], knobs: list[dict], params: Params) -> str:
    """
    Purpose:    The written result of Project B. Every number in it is worked out here.
    Input:      outcomes, list of Outcomes.
                knobs, rows from run_knobs.
                params, Params.
    Output:     str, Markdown.
    Complexity: O(trips) time, O(trips) memory.
    Hazards:    none.
    """
    shared = on_shared_maps(outcomes)
    table = to_table(shared)
    maps = len({outcome.job.map_seed for outcome in shared})
    percent = "{:.0%}".format
    limit = params.compare.breaks_below
    visits = full_visits(to_table(outcomes))
    visits["planner"] = visits["planner"].map({p.value: name for p, name in NAMES.items()})
    visits["machines"] = visits["machines"].map("{:.1f}".format)
    visits["reward"] = visits["reward"].map("{:.0f}".format)
    turned = pd.DataFrame(
        [
            {
                "knob": row["knob"],
                "planner": NAMES[Planner(row["planner"])],
                "full": f"{row['machines'].count(row['all_machines'])} of {len(row['machines'])}",
            }
            for row in knobs
        ]
    ).pivot(index="knob", columns="planner", values="full")
    turned = turned.loc[list(params.knobs)]
    exits = exit_shares(table).map(percent)
    exits.columns = [f"{style}, {TRIALS[Trial(trial)].lower()}" for style, trial in exits.columns]
    sections = [
        "# Project B: which planner breaks first?",
        "A score of 100% is the best possible trip: every machine, in the fewest moves."
        " 0% means that it earned nothing, or lost points.",
        f"Planners are compared on the maps that all of them practised on: {maps} for each style"
        f" and size. The table learners trained {params.compare.table_repeats} times on each, the"
        " neural learners once. Every number is an average.",
        "## Score on the map they practised on",
        markdown(mean_scores(table, Trial.HOME).map(percent), "Planner"),
        f"## Smallest map where the score falls below {limit:.0%}",
        markdown(first_break(table, limit), "Planner"),
        "## Score with one cell of their route blocked",
        "When the map changes, the search planners read the new map and plan again. The learners"
        " get no new practice: the neural ones see the new map, the tables see nothing.",
        markdown(mean_scores(table, Trial.BLOCKED).map(percent), "Planner"),
        "## Score on maps they never saw",
        markdown(mean_scores(table, Trial.UNSEEN).map(percent), "Planner"),
        "## How often they reach the exit",
        markdown(exits, "Planner"),
        "## Cost of getting ready",
        markdown(effort(table), "Planner"),
        "## Episodes until the score stops changing",
        markdown(settling(table), "Planner"),
        "## The legacy claim: deep scan or quick scan? (10x10)",
        f"Table learners only, on all {len(params.maps.seeds)} maps of each style.",
        markdown(visits.set_index("style"), "Style"),
        "## One change at a time: trainings that visit every machine (10x10 corridors)",
        markdown(turned, "Change"),
    ]
    return "\n\n".join(sections) + "\n"
