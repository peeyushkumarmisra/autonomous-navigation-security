"""
views.py
What:  Shows the network what the robot sees: four pictures of the map, with walls, machines that
       are left, the exit and the robot.
Core:  MapViews
Shell: none
"""

import torch

from navigate.world import State, World

PICTURES = ("walls", "machines", "exit", "robot")


class MapViews:
    """
    Every picture of one map, drawn once. A place is (cell number, visited), so the memory stores
    two numbers per situation instead of a whole picture.
    """

    def __init__(self, world: World, device: str) -> None:
        """
        Purpose:    Draws everything except the machines, which disappear as they are visited.
        Input:      world, World.
                    device, str, "cpu" or "cuda".
        Output:     None.
        Complexity: O(cells * size^2) time and memory.
        Hazards:    A network only fits maps of the size it was built for.
        """
        grid = world.grid
        area = grid.free.size
        cells = [*world.landings, grid.exit]
        spots = torch.tensor([cell.row * grid.size + cell.col for cell in cells])
        walls, machines, exit_, robot = (index * area for index in range(len(PICTURES)))
        blank = torch.zeros(len(PICTURES) * area)
        blank[walls : walls + area] = torch.from_numpy(~grid.free).flatten().float()
        blank[exit_ + grid.exit.row * grid.size + grid.exit.col] = 1.0
        pictures = blank.repeat(len(cells), 1)
        pictures[torch.arange(len(cells)), robot + spots] = 1.0
        asset_spots = [asset.cell.row * grid.size + asset.cell.col for asset in grid.assets]
        self.numbers = {cell: number for number, cell in enumerate(cells)}
        self.inputs = len(blank)
        self.pictures = pictures.to(device)
        self.asset_spots = (machines + torch.tensor(asset_spots)).to(device)
        self.asset_bits = (1 << torch.arange(len(asset_spots))).to(device)

    def places(self, states: list[State]) -> torch.Tensor:
        """
        Purpose:    Packs states into the two numbers the memory keeps.
        Input:      states, list of n States on this map.
        Output:     (n, 2) int64: cell number and visited.
        Complexity: O(n) time, O(n) memory.
        Hazards:    KeyError when a state is inside a wall. Room for 63 machines at most.
        """
        pairs = [(self.numbers[state.cell], state.visited) for state in states]
        return torch.tensor(pairs, device=self.pictures.device)

    def look(self, places: torch.Tensor) -> torch.Tensor:
        """
        Purpose:    Draws the pictures for a batch of places.
        Input:      places (n, 2) int64, from places().
        Output:     (n, inputs) float32, zeros and ones.
        Complexity: O(n * size^2) time and memory.
        Hazards:    none.
        """
        numbers, visited = places[:, 0], places[:, 1:]
        left = ((visited & self.asset_bits) == 0).float()
        pictures = self.pictures[numbers]
        pictures[:, self.asset_spots] = left
        return pictures
