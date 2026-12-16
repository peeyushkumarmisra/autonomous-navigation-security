# 007: Wheels for the speed, gyro for the turning

## Context

After five machines Nav2 reported that three others could not be reached, although the way was
free. A recording of the true position next to every sensor showed the cause: the wheels slip when
the robot turns on the spot. The heading from the wheels was off by up to 20 degrees per turn and
by 64 degrees after two minutes. The gyro stayed within 0.6 degrees.

## Decision

`robot_localization` joins the two sensors: forward speed from the wheels, turning speed from the
gyro. Nav2 only sees the joined estimate.

## Alternatives

- **Tune Nav2 until it copes:** hides the fault and breaks on the next map.
- **A smaller physics step:** tested, the wheels slipped just as much.

## Consequences

- Nav2's position is off by 5 to 7 cm on average over complete patrols.
- Each movement now depends on one sensor. Faking either one misleads the robot, which is why
  [009](009-monitor-without-a-kalman-filter.md) watches both.
