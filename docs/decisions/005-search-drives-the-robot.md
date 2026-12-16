# 005: Search drives the robot, not reinforcement learning

## Context

Project B compared six planners on the same maps: two with search, four that learn (Q-learning and
SARSA, each with a table and with a neural network).

## Decision

The robot drives with exact search: A* finds the walks between machines, and Held-Karp finds the
best order of the ten machines.

## Alternatives

| Planner | Known map, 20x20 corridors | One cell blocked | Getting ready, 20x20 |
|---|---|---|---|
| Search, exact order | 100% | 100% | no training |
| Search, nearest machine first | 99% | 99% | no training |
| Q-learning, table | 71% | 0% | 1.3 s |
| Q-learning, neural | 20% | 0% | 937 s |

100% is the best possible trip. Two maps per cell, one training per network.

## Consequences

- The route is always the best one for the map, and it is planned again after every stop.
- Held-Karp tries every useful order, so it works for ten machines, not for hundreds.
- The comparison isn't the last word on learning. Networks that practise on many maps were not
  tested, and they are the fair next question.
