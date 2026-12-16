# 009: The sensor monitor has no Kalman filter

## Context

Someone who fakes the wheel sensors or the gyro can lead the robot astray. A slow drift is the
hardest case: every single step looks harmless.

## Decision

The monitor compares each sensor with the speed the robot was *told* to drive. An exponentially
weighted average (EWMA) adds up differences that stay. The tolerance is small while the robot stands
and larger while it moves. At the limit, the monitor raises an alarm and the planner stops the robot.

## Alternatives

- **An extended Kalman filter with the laser scanner:** built first. Without its laser input every
  result stayed the same, so it was removed. A third of the code does the same job.
- **Compare a sensor with its own past:** a filter that learns from the sensor follows a slow drift
  and never notices it.

## Consequences

- All four attacks are caught while the robot drives, after 5 to 15 seconds.
- No honest patrol raised an alarm with the final limits. The closest call was 0.70 of the limit.
- A frozen speed on a long straight is noticed late, because there it is the right speed.
- Someone who fakes the commands and the sensors together stays unnoticed.
- The limits come from simulation. A real robot needs its own clean recordings first.
