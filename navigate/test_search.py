"""
test_search.py
What:  Proves that Dijkstra and A* find the shortest walk, against a plain flood fill on all maps.
Core:  flood and every test
Shell: none; load_params reads the real params.yaml once
"""

import random
from collections import deque
from itertools import product

import pytest

from navigate.fakes import tiny_world
from navigate.maps.generate import generate_map
from navigate.maps.grid_map import Cell, neighbours
from navigate.params import load_params
from navigate.search import a_star, dijkstra, manhattan
from navigate.world import World

PARAMS = load_params()
MAPS = PARAMS.maps
ALL_MAPS = list(product(MAPS.styles, MAPS.sizes, MAPS.seeds))
PAIRS = 30


def flood(world, start):
    """Purpose: moves from start to every cell, the slow and obvious way, as a second opinion."""
    moves, queue = {start: 0}, deque([start])
    while queue:
        cell = queue.popleft()
        for target in neighbours(cell) if cell in world.landings else ():
            floor = target in world.landings or target == world.grid.exit
            if floor and target not in moves:
                moves[target] = moves[cell] + 1
                queue.append(target)
    return moves


@pytest.mark.parametrize(("style", "size", "seed"), ALL_MAPS)
def test_both_searches_find_the_shortest_walk(style, size, seed):
    """Purpose: the best possible score, and so every score, depends on this."""
    grid = generate_map(style, size, seed, MAPS.open_fraction, MAPS.roster)
    world, rng = World(grid, PARAMS.world), random.Random(seed)
    starts = sorted(world.landings)
    for _ in range(PAIRS):
        start, goal = rng.choice(starts), rng.choice([*starts, grid.exit])
        plain, guided = dijkstra(world, start, goal), a_star(world, start, goal)
        shortest = flood(world, start)
        assert len(plain.cells) == len(guided.cells) == shortest[goal] + 1
        assert guided.looked_at <= plain.looked_at
        assert manhattan(start, goal) <= shortest[goal]
        for walk in (plain, guided):
            assert (walk.cells[0], walk.cells[-1]) == (start, goal)
            assert all(
                b in neighbours(a) for a, b in zip(walk.cells, walk.cells[1:], strict=False)
            )


@pytest.mark.parametrize(
    ("start", "goal", "message"),
    [
        (Cell(3, 2), Cell(0, 1), "wall or the exit"),
        (Cell(0, 0), Cell(0, 1), "wall or the exit"),
        (Cell(0, 1), Cell(0, 0), "can't be reached"),
    ],
)
def test_impossible_walk_is_refused(start, goal, message):
    """Purpose: a missing walk must not turn into an empty route."""
    with pytest.raises(ValueError, match=message):
        a_star(tiny_world(), start, goal)
