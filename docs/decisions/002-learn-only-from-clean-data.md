# 002: Learn only from clean data

## Context

Real attacks can't be collected in advance. A classifier that was trained on known attacks finds
those attacks and nothing else.

## Decision

- Models and alarm lines are fitted on clean data only.
- Each alarm line sits where 1% of the clean validation data would be flagged.
- Attacks are seeded, random and logged. They are used for grading only, and the log is checked in
  both directions: no change without an entry, no entry without a change.

## Alternatives

- **Train on attacks:** better scores on the attacks in the list, no statement about new ones.
- **Choose the alarm line by looking at attacks:** this leaks the test into the design.

## Consequences

- False alarms are planned: about 1% per alarm line.
- Five alarm lines give five chances to be wrong. Together they flag 10% of clean test pictures. See
  [008](008-vote-over-a-visit.md) for what the robot does about it.
- Weak attacks slip through: a frozen sensor looks normal one reading at a time.
