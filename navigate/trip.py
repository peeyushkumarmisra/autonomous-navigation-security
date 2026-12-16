"""
trip.py
What:  Plays one episode from entry to end and reports what happened. Every planner is graded on
       the Trip it makes here.
Core:  take_trip, Trip
Shell: none
"""

from collections.abc import Callable
from dataclasses import dataclass

from navigate.maps.grid_map import Cell
from navigate.world import Action, Ending, State, World

Chooser = Callable[[State], Action | int]


# TYPED
@dataclass(frozen=True)
class Trip:
    """One finished episode. cells starts at the entry and has one more entry than moves."""

    cells: tuple[Cell, ...]
    reward: float
    machines: int
    ending: Ending

    @property
    def moves(self) -> int:
        """
        Purpose:    How long the trip took, bumps included.
        Input:      none.
        Output:     int, moves.
        Complexity: O(1) time, O(1) memory.
        Hazards:    none.
        """
        return len(self.cells) - 1

    @property
    def bumps(self) -> int:
        """
        Purpose:    How often the robot hit a wall.
        Input:      none.
        Output:     int, moves that didn't change the cell.
        Complexity: O(moves) time, O(1) memory.
        Hazards:    none.
        """
        return sum(a == b for a, b in zip(self.cells, self.cells[1:], strict=False))


def take_trip(world: World, choose: Chooser) -> Trip:
    """
    Purpose:    Grades any planner the same way: it only gets to say which move comes next.
    Input:      world, World.
                choose, a function from State to Action.
    Output:     Trip.
    Complexity: O(max_steps) time and memory, plus the cost of choose.
    Hazards:    Whatever choose raises. It always ends, because the world limits the moves.
    """
    state, ending, total = world.reset(), Ending.NONE, 0.0
    cells = [state.cell]
    while ending is Ending.NONE:
        state, reward, ending = world.step(state, choose(state))
        total += reward
        cells.append(state.cell)
    return Trip(tuple(cells), total, state.visited.bit_count(), ending)
