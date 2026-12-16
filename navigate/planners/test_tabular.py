"""
test_tabular.py
What:  Proves the one difference between Q-learning and SARSA, and that both can learn.
Core:  every test
Shell: none; load_params reads the real params.yaml once
"""

from dataclasses import replace

import pytest

from navigate.fakes import tiny_world
from navigate.maps.grid_map import Cell
from navigate.params import load_params
from navigate.planners.tabular import Rule, next_value, table_chooser, train_table
from navigate.trip import take_trip
from navigate.world import Action, State

UP, DOWN, LEFT, RIGHT = Action
REAL = load_params().tabular
PARAMS = replace(REAL, episodes=1500, explore_decay=0.995)
BEST_REWARD = 596
ALL_SEEN = 3


def test_the_one_line_that_differs():
    """Purpose: Q-learning looks at the best next move, SARSA at the one it will make."""
    values = [1.0, 5.0, 2.0, 0.0]
    assert next_value(Rule.Q_LEARNING, values, next_action=2) == values[1]
    assert next_value(Rule.SARSA, values, next_action=2) == values[2]


@pytest.mark.parametrize("rule", Rule)
def test_both_learners_find_the_best_trip(rule):
    """Purpose: on a map this small there is no excuse, so a miss means a bug."""
    world = tiny_world()
    learned = train_table(world, rule, PARAMS, seed=0)
    assert take_trip(world, table_chooser(learned.table, 0)).reward == BEST_REWARD
    assert len(learned.scores) == PARAMS.episodes
    assert learned.moves >= PARAMS.episodes


def test_learned_values_add_up():
    """Purpose: a value is the reward of the move plus the discounted value of what follows."""
    table = train_table(tiny_world(), Rule.Q_LEARNING, PARAMS, seed=0).table
    last, before = table[(Cell(2, 2), ALL_SEEN)], table[(Cell(2, 1), ALL_SEEN)]
    assert last[DOWN] == pytest.approx(499, rel=1e-3)
    assert before[RIGHT] == pytest.approx(-1 + PARAMS.discount * 499, rel=1e-3)


def test_running_out_of_time_is_not_the_end_of_the_road():
    """Purpose: after a cut-off the robot could still earn more, so the next value counts."""
    world = tiny_world(steps_per_cell=1 / 16)
    assert world.max_steps == 1
    curious = replace(PARAMS, explore_end=1.0)
    values = train_table(world, Rule.Q_LEARNING, curious, seed=0).table[(Cell(0, 1), 0)]
    assert values[DOWN] == pytest.approx(-1, rel=1e-3)
    assert values[LEFT] == pytest.approx(-5 + PARAMS.discount * -1, rel=1e-3)


def test_same_seed_gives_the_same_table():
    """Purpose: a result nobody can repeat can't be defended."""
    runs = [train_table(tiny_world(), Rule.SARSA, PARAMS, seed) for seed in (1, 1, 2)]
    assert runs[0] == runs[1]
    assert runs[0] != runs[2]


def test_new_situation_gets_a_repeatable_random_move():
    """Purpose: on an unseen map the table knows nothing, and must not crash."""
    known, new = State(Cell(1, 1), 0, 0), State(Cell(2, 2), 0, 0)
    table = {(known.cell, known.visited): [0.0, 0.0, 9.0, 0.0]}
    first, again = table_chooser(table, 7), table_chooser(table, 7)
    moves = [first(new) for _ in range(50)]
    assert moves == [again(new) for _ in range(50)]
    assert set(moves) == set(Action)
    assert first(known) == LEFT
