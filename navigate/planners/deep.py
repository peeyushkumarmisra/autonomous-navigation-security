"""
deep.py
What:  Q-learning and SARSA again, with a neural network instead of a table. Same network, same
       practice; the two differ in one line, next_values.
Core:  next_values, explore_rate, build_net, Memory, train_net, net_chooser
Shell: none
"""

import random
from dataclasses import dataclass, field

import torch
from torch import nn

from navigate.params import DeepParams
from navigate.planners.tabular import Rule
from navigate.planners.views import MapViews
from navigate.trip import Chooser
from navigate.world import Action, Ending, State, World


# TYPED
@dataclass(frozen=True)
class Batch:
    """n remembered moves: where, what, what it earned, and what came next."""

    places: torch.Tensor
    actions: torch.Tensor
    rewards: torch.Tensor
    next_places: torch.Tensor
    next_actions: torch.Tensor
    going_on: torch.Tensor


@dataclass
class Memory:
    """The last moves made, stored in a ring: the newest round overwrites the oldest."""

    room: int
    device: str
    kept: int = 0
    at: int = 0
    columns: dict[str, torch.Tensor] = field(default_factory=dict)

    def add(self, batch: Batch) -> None:
        """
        Purpose:    Remembers one round of moves.
        Input:      batch, Batch of n moves. n must divide room.
        Output:     None. Changes this memory.
        Complexity: O(n) time; O(room) memory on the first call.
        Hazards:    none; DeepParams has checked that room holds whole rounds.
        """
        count = len(batch.actions)
        for name, values in vars(batch).items():
            if name not in self.columns:
                shape = (self.room, *values.shape[1:])
                self.columns[name] = torch.zeros(shape, dtype=values.dtype, device=self.device)
            self.columns[name][self.at : self.at + count] = values
        self.at = (self.at + count) % self.room
        self.kept = min(self.room, self.kept + count)

    def draw(self, count: int) -> Batch:
        """
        Purpose:    Picks old moves at random, because neighbouring moves are too alike to learn
                    from together.
        Input:      count, int.
        Output:     Batch of count moves; the same move can appear twice.
        Complexity: O(count) time, O(count) memory.
        Hazards:    Uses torch's global random numbers.
        """
        picks = torch.randint(0, self.kept, (count,), device=self.device)
        return Batch(**{name: values[picks] for name, values in self.columns.items()})


# TYPED
@dataclass(frozen=True)
class LearnedNet:
    """What training leaves behind: the network, the score of every episode, and all moves made."""

    net: nn.Module
    scores: list[float]
    moves: int


def next_values(rule: Rule, values: torch.Tensor, next_actions: torch.Tensor) -> torch.Tensor:
    """
    Purpose:    The one difference between the two learners, for a whole batch. The twin of
                next_value in tabular.py.
    Input:      rule, Rule.
                values (n, 4) float32, the values of the next situations.
                next_actions (n,) int64, the moves really chosen there.
    Output:     (n,) float32.
    Complexity: O(n) time, O(n) memory.
    Hazards:    SARSA's remembered moves come from an older version of the network.
    """
    if rule is Rule.Q_LEARNING:
        return values.max(dim=1).values
    return values.gather(1, next_actions[:, None]).squeeze(1)


def explore_rate(done: float, params: DeepParams) -> float:
    """
    Purpose:    Share of random moves: fades in a straight line, then stays.
    Input:      done, float 0 to 1, part of the practice that is over.
                params, DeepParams.
    Output:     float 0 to 1.
    Complexity: O(1) time, O(1) memory.
    Hazards:    none.
    """
    faded = min(1.0, done / params.explore_share)
    return params.explore_start + (params.explore_end - params.explore_start) * faded


def build_net(inputs: int, hidden: tuple[int, ...]) -> nn.Sequential:
    """
    Purpose:    The network both learners share: pictures in, one value per move out.
    Input:      inputs, int.
                hidden, neurons per hidden layer.
    Output:     nn.Sequential, (n, inputs) to (n, 4) float32.
    Complexity: O(inputs * hidden) memory.
    Hazards:    Starts from torch's global random numbers.
    """
    sizes = (inputs, *hidden)
    layers: list[nn.Module] = []
    for wide, narrow in zip(sizes, sizes[1:], strict=False):
        layers += [nn.Linear(wide, narrow), nn.ReLU()]
    return nn.Sequential(*layers, nn.Linear(sizes[-1], len(Action)))


def train_net(world: World, rule: Rule, params: DeepParams, seed: int) -> LearnedNet:
    """
    Purpose:    Learns one map by playing several episodes side by side and replaying old moves.
    Input:      world, World.
                rule, Rule.
                params, DeepParams.
                seed, int, fixes every random choice.
    Output:     LearnedNet.
    Complexity: O(moves * hidden * size^2 * batch / players) time, O(memory) memory.
    Hazards:    Sets torch's global seed. cpu and cuda give slightly different networks.
    """
    torch.manual_seed(seed)
    rng = random.Random(seed)
    views = MapViews(world, params.device)
    net = build_net(views.inputs, params.hidden).to(params.device)
    target_net = build_net(views.inputs, params.hidden).to(params.device)
    target_net.load_state_dict(net.state_dict())
    optimiser = torch.optim.Adam(net.parameters(), lr=params.learning_rate, fused=True)
    memory = Memory(params.memory, params.device)

    def pick(states: list[State], explore: float) -> list[int]:
        """Purpose: one move per player: random with probability explore, else the best one."""
        with torch.no_grad():
            best = net(views.look(views.places(states))).argmax(dim=1).tolist()
        return [rng.randrange(len(Action)) if rng.random() < explore else move for move in best]

    def learn(batch: Batch) -> None:
        """Purpose: one step towards reward + discount * value of what comes next."""
        with torch.no_grad():
            values = target_net(views.look(batch.next_places))
            future = next_values(rule, values, batch.next_actions)
            goals = batch.rewards + params.discount * future * batch.going_on
        guesses = net(views.look(batch.places)).gather(1, batch.actions[:, None]).squeeze(1)
        optimiser.zero_grad()
        nn.functional.smooth_l1_loss(guesses, goals).backward()
        nn.utils.clip_grad_norm_(net.parameters(), params.max_grad)
        optimiser.step()

    rounds = params.moves_per_cell * world.grid.free.size // params.players
    states = [world.reset()] * params.players
    actions = pick(states, params.explore_start)
    running, scores = [0.0] * params.players, []
    for number in range(rounds):
        explore = explore_rate(number / rounds, params)
        turns = [world.step(*pair) for pair in zip(states, actions, strict=True)]
        landed = [turn.state for turn in turns]
        next_actions = pick(landed, explore)
        going_on = [turn.ending is not Ending.EXIT for turn in turns]
        memory.add(
            Batch(
                places=views.places(states),
                actions=torch.tensor(actions),
                rewards=torch.tensor([turn.reward * params.reward_scale for turn in turns]),
                next_places=views.places(landed),
                next_actions=torch.tensor(next_actions),
                going_on=torch.tensor(going_on, dtype=torch.float32),
            )
        )
        states, actions = landed, next_actions
        running = [total + turn.reward for total, turn in zip(running, turns, strict=True)]
        over = [i for i, turn in enumerate(turns) if turn.ending is not Ending.NONE]
        if over:
            starts = pick([world.reset()] * len(over), explore)
            for player, action in zip(over, starts, strict=True):
                scores.append(running[player])
                running[player], states[player], actions[player] = 0.0, world.reset(), action
        if memory.kept >= params.warm_up:
            learn(memory.draw(params.batch))
        if number % params.copy_every == 0:
            target_net.load_state_dict(net.state_dict())
    return LearnedNet(net, scores, rounds * params.players)


def net_chooser(net: nn.Module, world: World, device: str) -> Chooser:
    """
    Purpose:    Plays a finished network without exploring, on any map of the same size.
    Input:      net, from train_net.
                world, World to play on.
                device, str, where net lives.
    Output:     Chooser for take_trip.
    Complexity: O(hidden * size^2) time per move.
    Hazards:    Can walk in circles until the time is up, because it has no memory of its own.
    """
    views = MapViews(world, device)

    def choose(state: State) -> int:
        """Purpose: the move with the highest value."""
        with torch.no_grad():
            return int(net(views.look(views.places([state]))).argmax())

    return choose
