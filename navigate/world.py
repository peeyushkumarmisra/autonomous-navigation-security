"""
world.py
What:  The rules of the patrol: where a move leads, what it earns and when it ends. Every planner,
       in training and in testing, uses this one step().
Core:  World (it never changes after construction)
Shell: none
"""

from dataclasses import dataclass, field
from enum import Enum, IntEnum, auto
from typing import NamedTuple

from navigate.maps.grid_map import Cell, GridMap, neighbours
from navigate.params import WorldParams


# TYPED
class Action(IntEnum):
    """The four moves, in the same order as MOVES in grid_map.py."""

    UP = 0
    DOWN = 1
    LEFT = 2
    RIGHT = 3


# TYPED
class Ending(Enum):
    """Why an episode is over. TIME_UP means it was cut short, not that the robot got out."""

    NONE = auto()
    EXIT = auto()
    TIME_UP = auto()


# TYPED
class State(NamedTuple):
    """Everything that changes during an episode. Bit i of visited is asset i."""

    cell: Cell
    visited: int
    steps: int


# TYPED
class Transition(NamedTuple):
    """What one move led to."""

    state: State
    reward: float
    ending: Ending


# TYPED
@dataclass(frozen=True)
class World:
    """
    One map with its scoring. The two tables are worked out once, so step() only looks things up:
    landings[cell][action] is where a move ends, bits[cell] is the machine's bit in visited. The
    exit has no landings, because the episode is over there.
    """

    grid: GridMap
    rules: WorldParams
    max_steps: int = field(init=False)
    landings: dict[Cell, tuple[Cell, ...]] = field(init=False, repr=False)
    bits: dict[Cell, int] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        """
        Purpose:    Builds the tables, so millions of moves don't repeat the same wall checks.
        Input:      the first two fields.
        Output:     None. Fills in the other three fields.
        Complexity: O(size^2) time, O(size^2) memory.
        Hazards:    none; GridMap has already refused every broken map.
        """
        grid = self.grid
        floor = [
            Cell(row, col)
            for row in range(grid.size)
            for col in range(grid.size)
            if grid.free[row, col]
        ]
        walkable = set(floor)
        landings = {
            cell: tuple(target if target in walkable else cell for target in neighbours(cell))
            for cell in floor
            if cell != grid.exit
        }
        bits = {asset.cell: 1 << index for index, asset in enumerate(grid.assets)}
        object.__setattr__(self, "max_steps", round(self.rules.steps_per_cell * grid.free.size))
        object.__setattr__(self, "landings", landings)
        object.__setattr__(self, "bits", bits)

    def reset(self) -> State:
        """
        Purpose:    Starts an episode.
        Input:      none.
        Output:     State at the entry, nothing visited, 0 steps.
        Complexity: O(1) time, O(1) memory.
        Hazards:    none.
        """
        return State(self.grid.entry, 0, 0)

    def step(self, state: State, action: Action) -> Transition:
        """
        Purpose:    The one place a move is judged, so all planners play by the same rules.
        Input:      state, State, where the robot is now. It isn't changed.
                    action, Action, or its number 0 to 3.
        Output:     Transition: the new state, the reward, and whether the episode is over.
        Complexity: O(1) time, O(1) memory.
        Hazards:    ValueError when the robot is in a wall, at the exit, or out of steps.
        """
        cell, visited, steps = state
        # CONTRACT
        if cell not in self.landings:
            raise ValueError(f"no moves from {cell}: it's a wall or the exit")
        if steps >= self.max_steps:
            raise ValueError("out of steps; call reset()")
        target = self.landings[cell][action]
        steps += 1
        if target == cell:
            reward = self.rules.bump
        else:
            fresh = self.bits.get(target, 0) & ~visited
            visited |= fresh
            reward = self.rules.asset if fresh else self.rules.step
        ending = Ending.NONE
        if target == self.grid.exit:
            reward += self.exit_bonus(visited)
            ending = Ending.EXIT
        elif steps == self.max_steps:
            ending = Ending.TIME_UP
        return Transition(State(target, visited, steps), reward, ending)

    def exit_bonus(self, visited: int) -> float:
        """
        Purpose:    Pays for leaving: the full bonus, or less for each machine that was missed.
        Input:      visited, int, the bits of the machines seen.
        Output:     float, 0 or more.
        Complexity: O(1) time, O(1) memory.
        Hazards:    none.
        """
        missed = len(self.bits) - visited.bit_count()
        if not missed:
            return self.rules.exit_full
        return max(0.0, self.rules.exit_part - self.rules.missed * missed)
