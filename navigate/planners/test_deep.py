"""
test_deep.py
What:  Proves the parts of the neural learners one by one, then that both can learn a small map.
Core:  every test
Shell: none; load_params reads the real params.yaml once
"""

from dataclasses import replace

import pytest
import torch

from navigate.fakes import tiny_world
from navigate.params import load_params
from navigate.planners.deep import Batch, Memory, explore_rate, net_chooser, next_values, train_net
from navigate.planners.tabular import Rule, next_value
from navigate.trip import take_trip

REAL = load_params().deep
PARAMS = replace(REAL, moves_per_cell=1500, hidden=(32,), memory=8000, warm_up=500, copy_every=50)
BEST_REWARD = 596


def numbered(first):
    """Purpose: two moves whose every field carries its own number."""
    ids = torch.tensor([first, first + 1])
    pairs = torch.stack([ids, ids], dim=1)
    return Batch(pairs, ids, ids.float(), pairs, ids, ids.float())


@pytest.mark.parametrize("rule", Rule)
def test_batch_rule_is_the_table_rule(rule):
    """Purpose: table and network must differ in memory only, not in what they learn."""
    values = torch.randn(64, 4, generator=torch.Generator().manual_seed(0))
    actions = torch.arange(64) % 4
    expected = [
        next_value(rule, row, action)
        for row, action in zip(values.tolist(), actions.tolist(), strict=True)
    ]
    assert next_values(rule, values, actions).tolist() == expected


def test_random_moves_fade_out_and_stay_low():
    """Purpose: explore first, then use what was learned."""
    rates = [explore_rate(done, REAL) for done in (0, REAL.explore_share / 2, 0.5, 1)]
    middle = (REAL.explore_start + REAL.explore_end) / 2
    assert rates == pytest.approx([REAL.explore_start, middle, REAL.explore_end, REAL.explore_end])


def test_memory_forgets_the_oldest_and_keeps_moves_whole():
    """Purpose: a reward glued to another move's action would teach nonsense."""
    room = 4
    memory = Memory(room, "cpu")
    for first in (0, 2, 4):
        memory.add(numbered(first))
    drawn = memory.draw(200)
    assert memory.kept == room
    assert set(drawn.actions.tolist()) == {2, 3, 4, 5}
    for values in vars(drawn).values():
        assert values.reshape(200, -1)[:, 0].tolist() == drawn.actions.tolist()


@pytest.mark.parametrize("rule", Rule)
def test_both_learners_find_the_best_trip(rule):
    """Purpose: on a map this small there is no excuse, so a miss means a bug."""
    world = tiny_world()
    trained = train_net(world, rule, PARAMS, seed=0)
    assert take_trip(world, net_chooser(trained.net, world, "cpu")).reward == BEST_REWARD
    assert trained.moves == PARAMS.moves_per_cell * world.grid.free.size
    assert trained.scores


def test_same_seed_gives_the_same_network():
    """Purpose: a result nobody can repeat can't be defended."""
    short = replace(PARAMS, moves_per_cell=80)
    runs = [train_net(tiny_world(), Rule.SARSA, short, seed) for seed in (1, 1, 2)]
    weights = [torch.cat([part.flatten() for part in run.net.parameters()]) for run in runs]
    assert weights[0].equal(weights[1])
    assert not weights[0].equal(weights[2])
