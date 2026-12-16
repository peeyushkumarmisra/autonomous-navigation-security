"""
test_world.py
What:  Proves the rules in world.py: by hand on a tiny map, and against the legacy scoring on all
       30 maps.
Core:  legacy_step, play and every test
Shell: none; load_params reads the real params.yaml once
"""

import random
from itertools import product

import pytest

from navigate.fakes import tiny_world
from navigate.maps.generate import MapStyle, generate_map
from navigate.maps.grid_map import MOVES, Cell
from navigate.params import load_params
from navigate.world import Action, Ending, State, World

UP, DOWN, LEFT, RIGHT = Action
PARAMS = load_params()
MAPS, RULES = PARAMS.maps, PARAMS.world
ALL_MAPS = list(product(MAPS.styles, MAPS.sizes, MAPS.seeds))
LEGACY_SIZE, LEGACY_STEPS = 10, 250
TINY_STEPS = 40


def play(world, actions):
    """Purpose: plays a list of moves and returns every Transition."""
    state, results = world.reset(), []
    for action in actions:
        results.append(world.step(state, action))
        state = results[-1].state
    return results


def legacy_step(grid, cell, visited, move):
    """Purpose: the legacy scoring, rewritten for any size, as a second opinion on step()."""
    target = Cell(cell.row + move.row, cell.col + move.col)
    inside = min(target) >= 0 and max(target) < grid.size
    if not inside or not grid.free[target]:
        return cell, visited, -5
    cells = [asset.cell for asset in grid.assets]
    reward = -1
    if target in cells and not visited >> cells.index(target) & 1:
        visited |= 1 << cells.index(target)
        reward = 50
    if target == grid.exit:
        missed = len(cells) - visited.bit_count()
        reward += max(0, 100 - 10 * missed) if missed else 500
    return target, visited, reward


@pytest.mark.parametrize(("style", "size", "seed"), ALL_MAPS)
def test_random_walks_match_the_legacy_rules(style, size, seed):
    """Purpose: B4 repeats a legacy result, so every move must score as it did there."""
    grid = generate_map(style, size, seed, MAPS.open_fraction, MAPS.roster)
    world, rng = World(grid, RULES), random.Random(seed)
    state = world.reset()
    for _ in range(5000):
        action = rng.choice(list(Action))
        result = world.step(state, action)
        expected = legacy_step(grid, state.cell, state.visited, MOVES[action])
        assert (result.state.cell, result.state.visited, result.reward) == expected
        state = result.state if result.ending is Ending.NONE else world.reset()


def test_episode_starts_at_the_entry():
    """Purpose: every planner starts from the same place with nothing done."""
    assert tiny_world().reset() == State(Cell(0, 1), visited=0, steps=0)


def test_perfect_tour_pays_the_full_bonus():
    """Purpose: the score a planner is trying to reach."""
    results = play(tiny_world(), [DOWN, RIGHT, DOWN, LEFT, RIGHT, DOWN])
    assert [result.reward for result in results] == [-1, 50, -1, 50, -1, 499]
    assert [result.state.visited for result in results] == [0, 1, 1, 3, 3, 3]
    assert results[-1].ending is Ending.EXIT


def test_leaving_early_pays_less_for_each_missed_machine():
    """Purpose: the choice between a quick scan and a deep scan comes from this rule."""
    quick = [DOWN, RIGHT, DOWN, DOWN]
    assert play(tiny_world(), quick)[-1].reward == -1 + 100 - 10
    assert play(tiny_world(missed=200), quick)[-1].reward == -1


def test_machine_pays_only_once():
    """Purpose: otherwise a planner would step on and off one machine forever."""
    results = play(tiny_world(), [DOWN, RIGHT, LEFT, RIGHT])
    assert [result.reward for result in results] == [-1, 50, -1, -1]


def test_walking_into_a_wall_still_uses_up_time():
    """Purpose: in the legacy code, bumps never ended an episode, so it could run forever."""
    results = play(tiny_world(), [LEFT] * TINY_STEPS)
    assert {result.reward for result in results} == {-5}
    assert results[-2].ending is Ending.NONE
    assert results[-1] == (State(Cell(0, 1), 0, TINY_STEPS), -5, Ending.TIME_UP)


def test_reaching_the_exit_on_the_last_move_counts():
    """Purpose: getting out in time must not be reported as running out of time."""
    last = tiny_world().step(State(Cell(2, 2), visited=0, steps=TINY_STEPS - 1), DOWN)
    assert last.ending is Ending.EXIT


def test_legacy_size_keeps_the_legacy_time_limit():
    """Purpose: B4 repeats the legacy result, so an episode must be equally long."""
    grid = generate_map(MapStyle.ROOMS, LEGACY_SIZE, 0, MAPS.open_fraction, MAPS.roster)
    assert World(grid, RULES).max_steps == LEGACY_STEPS


@pytest.mark.parametrize(
    ("state", "message"),
    [
        (State(Cell(0, 0), 0, 0), "wall or the exit"),
        (State(Cell(-1, 1), 0, 0), "wall or the exit"),
        (State(Cell(3, 2), 3, 6), "wall or the exit"),
        (State(Cell(1, 1), 0, TINY_STEPS), "out of steps"),
    ],
)
def test_impossible_state_is_refused(state, message):
    """Purpose: a planner bug shows up here, not as a strange learning curve."""
    with pytest.raises(ValueError, match=message):
        tiny_world().step(state, UP)
