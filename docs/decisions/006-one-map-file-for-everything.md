# 006: One map file for the planners, Nav2 and Gazebo

## Context

Three programs need the same map: the planners, Nav2 (to find out where the robot is) and Gazebo (to
build the walls). Three hand-made copies would drift apart.

## Decision

The map generator saves Nav2's own format, an image plus a YAML file. The positions of the machines
sit in the same YAML file, in a block that Nav2 ignores. `world.py` builds the Gazebo world from
that file.

## Alternatives

- **Draw the world by hand in Gazebo:** nobody notices when it no longer matches the map.
- **Let the robot map the world with SLAM:** more realistic, but the map is known here, and the
  question of this project is whether data can be trusted.

## Consequences

- One seed gives one map, everywhere. A test compares all 30 worlds with their maps, cell by cell.
- The machines stand on top of the walls, above the laser. Otherwise they would be obstacles that the
  map doesn't know.
