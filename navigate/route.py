"""
route.py
What:  Decides the order of the machines and walks it with A*. These are the two planners that
       don't learn: nearest_first is quick, best_order is the best score anyone can get.
Core:  walk_through, nearest_first, best_order
Shell: none
"""

from collections.abc import Iterable

from navigate.maps.grid_map import Cell
from navigate.search import a_star
from navigate.trip import Trip, take_trip
from navigate.world import Action, World


def walk_through(world: World, stops: Iterable[Cell]) -> Trip:
    """
    Purpose:    Turns an order of stops into a graded Trip, scored by the same rules as a learner.
    Input:      world, World.
                stops, Cells to pass in this order, the exit last.
    Output:     Trip.
    Complexity: O(stops * cells * log(cells)) time, O(moves) memory.
    Hazards:    ValueError when a stop can't be reached. RuntimeError when the trip ends early,
                which means the stops didn't finish at the exit.
    """
    actions, cell = [], world.grid.entry
    for stop in stops:
        for target in a_star(world, cell, stop).cells[1:]:
            actions.append(Action(world.landings[cell].index(target)))
            cell = target
    # NEGATIVE SPACE
    if cell != world.grid.exit:
        raise RuntimeError("the last stop must be the exit")
    plan = iter(actions)
    return take_trip(world, lambda state: next(plan))


def nearest_first(world: World) -> Trip:
    """
    Purpose:    The simple planner: always walk to the closest machine that is left.
    Input:      world, World.
    Output:     Trip that visits every machine.
    Complexity: O(assets^2 * cells * log(cells)) time, O(cells) memory.
    Hazards:    Greedy, so a bad early choice can cost a long walk back.
    """
    left = {asset.cell for asset in world.grid.assets}
    cell, stops = world.grid.entry, []
    while left:
        walks = {stop: a_star(world, cell, stop).cells for stop in left}
        cell = min(walks, key=lambda stop: (len(walks[stop]), stop))
        stops.append(cell)
        left -= set(walks[cell])
    return walk_through(world, [*stops, world.grid.exit])


def best_order(world: World) -> Trip:
    """
    Purpose:    The measuring stick: the shortest walk past every machine (Held-Karp). No planner
                can visit them all in fewer moves.
    Input:      world, World.
    Output:     Trip that visits every machine.
    Complexity: O(assets^2 * 2^assets) time, O(assets * 2^assets) memory.
    Hazards:    Doubles with each extra machine: instant for 10, seconds for 15, hopeless for 25.
    """
    stops = [asset.cell for asset in world.grid.assets]
    count = len(stops)
    between = [[len(a_star(world, a, b).cells) - 1 for b in stops] for a in stops]
    leave = [len(a_star(world, stop, world.grid.exit).cells) - 1 for stop in stops]
    best = {
        (1 << i, i): (len(a_star(world, world.grid.entry, stop).cells) - 1, (i,))
        for i, stop in enumerate(stops)
    }
    for _ in range(count - 1):
        longer: dict[tuple[int, int], tuple[int, tuple[int, ...]]] = {}
        for (seen, last), (moves, order) in best.items():
            for i in range(count):
                if not seen >> i & 1:
                    key, option = (seen | 1 << i, i), (moves + between[last][i], (*order, i))
                    longer[key] = min(longer.get(key, option), option)
        best = longer
    _, order = min((moves + leave[last], order) for (_, last), (moves, order) in best.items())
    return walk_through(world, [*(stops[i] for i in order), world.grid.exit])
