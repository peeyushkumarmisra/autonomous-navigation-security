# 008: The robot votes over a whole visit

## Context

Project A's inspector calls a machine suspicious after a single odd picture or reading. A visit has
8 pictures and 10 readings. On honest machines that raises an alarm in about every second visit, and
nobody would listen to such a robot for long.

## Decision

A machine is suspicious when at least 3 of 8 pictures or 2 of 10 readings are odd, or when the
readings belong to another type of machine. The limits come from clean validation data.

A machine that no model knows is never trusted. The robot says that it doesn't know it.

## Alternatives

- **Raise the alarm lines:** every detector would need its own new compromise.
- **Keep every single alarm:** catches a little more, and half of it is noise.

## Consequences

| Visits | Called suspicious after one odd sign | Called suspicious by the vote |
|---|---|---|
| honest, test data | 46% | 2% |
| faked: readings of another type of machine | 100% | 100% |
| faked sensor: drift | 84% | 56% |
| faked sensor: freeze | 51% | 6% |
| faked camera: 8x8 sticker | 94% | 64% |
| faked camera: another machine | 98% | 97% |

- Strong attacks are still caught. Weak ones slip through more often, above all a frozen sensor.
