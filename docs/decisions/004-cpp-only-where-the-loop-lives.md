# 004: C++ only where the whole loop lives in C++

## Context

The plan was to write the grid world in C++ for speed and to call it from Python, because training
needs millions of moves.

## Decision

Project B is Python only. C++17 is used in Project C, where complete nodes run in C++: the planner,
the sensor monitor and the attacker.

## Alternatives

A C++ grid behind pybind11 was built and timed first:

| One move | Time |
|---|---|
| C++, called from Python | 910 to 950 ns |
| Python (the coursework code) | 360 ns |
| C++, with the loop in C++ too | 13.5 ns |

## Consequences

- Crossing the border between the languages once per move costs more than the move itself, so the
  simple version was also the faster one.
- In Project C the same idea pays off: the route search needs 0.4 ms in C++ and 15 ms in Python, with
  the same route length on all 30 maps.
