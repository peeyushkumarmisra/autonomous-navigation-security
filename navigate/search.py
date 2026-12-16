"""
search.py
What:  Finds the shortest walk between two cells. Dijkstra and A* are one function; A* only adds
       an estimate of the distance that is left.
Core:  no_estimate, manhattan, shortest_path, dijkstra, a_star
Shell: none
"""

import heapq
from collections.abc import Callable
from typing import NamedTuple

from navigate.maps.grid_map import Cell
from navigate.world import World

Estimate = Callable[[Cell, Cell], int]


# TYPED
class Walk(NamedTuple):
    """The cells from start to goal, both included, and how many cells the search looked at."""

    cells: tuple[Cell, ...]
    looked_at: int


def no_estimate(cell: Cell, goal: Cell) -> int:
    """
    Purpose:    Turns A* into Dijkstra: every direction looks equally good.
    Input:      cell, goal, Cells.
    Output:     0.
    Complexity: O(1) time, O(1) memory.
    Hazards:    none.
    """
    return 0


def manhattan(cell: Cell, goal: Cell) -> int:
    """
    Purpose:    The walk if there were no walls, which lets A* try promising cells first.
    Input:      cell, goal, Cells.
    Output:     int, moves.
    Complexity: O(1) time, O(1) memory.
    Hazards:    Must never be more than the real walk, or A* can miss the shortest one. It is
                safe here because every move changes the row or the column by exactly 1.
    """
    return abs(cell.row - goal.row) + abs(cell.col - goal.col)


def shortest_path(world: World, start: Cell, goal: Cell, estimate: Estimate) -> Walk:
    """
    Purpose:    The shortest walk from start to goal, the building block of every search route.
    Input:      world, World; its landings say where each move leads.
                start, goal, floor Cells. start can't be the exit.
                estimate, no_estimate or manhattan.
    Output:     Walk.
    Complexity: O(cells * log(cells)) time, O(cells) memory.
    Hazards:    ValueError when start has no moves or goal can't be reached.
    """
    # CONTRACT
    if start not in world.landings:
        raise ValueError(f"no moves from {start}: it's a wall or the exit")
    came_from = {start: start}
    moves_to = {start: 0}
    done = set()
    queue = [(estimate(start, goal), 0, start)]
    while queue:
        _, _, cell = heapq.heappop(queue)
        if cell in done:
            continue
        done.add(cell)
        if cell == goal:
            break
        for target in world.landings.get(cell, ()):
            moves = moves_to[cell] + 1
            if moves < moves_to.get(target, moves + 1):
                came_from[target], moves_to[target] = cell, moves
                left = estimate(target, goal)
                heapq.heappush(queue, (moves + left, left, target))
    if goal not in done:
        raise ValueError(f"{goal} can't be reached from {start}")
    cells = [goal]
    while cells[-1] != start:
        cells.append(came_from[cells[-1]])
    return Walk(tuple(reversed(cells)), len(done))


def dijkstra(world: World, start: Cell, goal: Cell) -> Walk:
    """
    Purpose:    The plain baseline: spreads out evenly until it meets the goal.
    Input:      as shortest_path, without an estimate.
    Output:     Walk.
    Complexity: O(cells * log(cells)) time, O(cells) memory.
    Hazards:    as shortest_path.
    """
    return shortest_path(world, start, goal, no_estimate)


def a_star(world: World, start: Cell, goal: Cell) -> Walk:
    """
    Purpose:    The same answer as Dijkstra, usually after looking at fewer cells.
    Input:      as shortest_path, without an estimate.
    Output:     Walk.
    Complexity: O(cells * log(cells)) time, O(cells) memory.
    Hazards:    as shortest_path.
    """
    return shortest_path(world, start, goal, manhattan)
