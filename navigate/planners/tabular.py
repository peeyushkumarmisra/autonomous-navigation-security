"""
tabular.py
What:  Q-learning and SARSA with a plain table: one row of four values per situation met. The two
       differ in one line, next_value.
Core:  next_value, best_action, train_table, table_chooser
Shell: none
"""

import random
from dataclasses import dataclass
from enum import StrEnum

from navigate.maps.grid_map import Cell
from navigate.params import TabularParams
from navigate.trip import Chooser
from navigate.world import Action, Ending, State, World

Table = dict[tuple[Cell, int], list[float]]


# TYPED
class Rule(StrEnum):
    """How a learner judges the next situation."""

    Q_LEARNING = "q_learning"
    SARSA = "sarsa"


# TYPED
@dataclass(frozen=True)
class Learned:
    """What training leaves behind: the table, the score of every episode, and all moves made."""

    table: Table
    scores: list[float]
    moves: int


def next_value(rule: Rule, values: list[float], next_action: int) -> float:
    """
    Purpose:    The one difference between the two learners. Q-learning assumes the best move comes
                next. SARSA uses the move it is really going to make, random ones included.
    Input:      rule, Rule.
                values, the 4 values of the next situation.
                next_action, int, the move already chosen there.
    Output:     float, expected reward from the next situation on.
    Complexity: O(1) time, O(1) memory.
    Hazards:    none.
    """
    return max(values) if rule is Rule.Q_LEARNING else values[next_action]


def best_action(values: list[float]) -> int:
    """
    Purpose:    The move the table likes most.
    Input:      values, 4 floats.
    Output:     int, 0 to 3. The first one wins a tie.
    Complexity: O(1) time, O(1) memory.
    Hazards:    none.
    """
    return values.index(max(values))


def train_table(world: World, rule: Rule, params: TabularParams, seed: int) -> Learned:
    """
    Purpose:    Learns one map by playing it many times, less and less at random.
    Input:      world, World.
                rule, Rule.
                params, TabularParams.
                seed, int, fixes every random choice.
    Output:     Learned.
    Complexity: O(episodes * max_steps) time, O(situations met) memory.
    Hazards:    The table knows this map only. Running out of time isn't treated as the end of the
                road, because the robot could still have earned more.
    """
    rng = random.Random(seed)
    actions = range(len(Action))
    table: Table = {}
    scores, moves, explore = [], 0, params.explore_start

    def look_up(state: State) -> list[float]:
        """Purpose: the four values of a situation, zeros when it is new."""
        return table.setdefault((state.cell, state.visited), [0.0] * len(Action))

    def pick(values: list[float]) -> int:
        """Purpose: a random move with probability explore, else the best one."""
        return rng.choice(actions) if rng.random() < explore else best_action(values)

    for _ in range(params.episodes):
        state, ending, score = world.reset(), Ending.NONE, 0.0
        values = look_up(state)
        action = pick(values)
        while ending is Ending.NONE:
            state, reward, ending = world.step(state, action)
            score += reward
            future = 0.0
            if ending is not Ending.EXIT:
                next_values = look_up(state)
                next_action = pick(next_values)
                future = next_value(rule, next_values, next_action)
            values[action] += params.learning_rate * (
                reward + params.discount * future - values[action]
            )
            values, action = next_values, next_action
        scores.append(score)
        moves += state.steps
        explore = max(params.explore_end, explore * params.explore_decay)
    return Learned(table, scores, moves)


def table_chooser(table: Table, seed: int) -> Chooser:
    """
    Purpose:    Plays a finished table without exploring.
    Input:      table, Table.
                seed, int, for situations the table has never met.
    Output:     Chooser for take_trip.
    Complexity: O(1) time and memory per move.
    Hazards:    A new situation gets a random move, as in the legacy code. On a map it wasn't
                trained on, that is most of them.
    """
    rng = random.Random(seed)

    def choose(state: State) -> int:
        """Purpose: the best known move, or a random one when nothing is known."""
        values = table.get((state.cell, state.visited))
        return rng.randrange(len(Action)) if values is None else best_action(values)

    return choose
