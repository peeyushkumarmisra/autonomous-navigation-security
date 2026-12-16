# 001: Split images by unit and by time, never at random

## Context

The 8,018 pictures show 51 machines ("units"). Pictures of one unit share the same design, and 239
of 7,967 neighbouring pictures are almost identical. A random split puts near copies of the test
pictures into the training data.

## Decision

`core/splits.py` holds out two kinds of data:

- **New units:** one whole machine per type that no model ever sees. They answer the question "does
  unknown but honest equipment raise false alarms?"
- **Known units:** each machine's pictures are cut into blocks in time order (train, validation,
  test), with one picture dropped at every border.

Every split has a fingerprint. A model stores the fingerprint it was trained with and refuses to run
on another split.

## Alternatives

- **Random split:** simple, but wrong here. The same colour features score 99.8% on a random split
  and 49.9% on machines they never saw.
- **Whole units only:** the detector that knows each single machine could not be tested, because it
  would never have seen the test machines.

## Consequences

- The scores are lower and honest.
- Test pictures are later poses than the validation pictures, so false alarms are higher on test
  data than the 1% the alarm lines were set for.
- Only two drones have enough pictures. One is held out, so the detectors know a single real drone.
