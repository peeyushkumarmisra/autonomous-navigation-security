# Autonomous Navigation Security

> **Status:** Finished, version 1.0.

**Goal:** An inspection robot that patrols a factory, checks every machine it reaches, and notices
when a machine's sensor data or camera image has been tampered with.

![The robot visits ten machines in Gazebo and judges each one](media/project_c_patrol.gif)

Green machines can be trusted, red ones can't. When someone fakes the robot's own sensors, it notices
that too, and stops:

![The gyro is faked, the monitor notices, the robot stops](media/project_c_attack.gif)

## Results

| Project | Question | Answer |
|---|---|---|
| **A. Inspect** | Can models that know only clean data catch tampering? | Strong attacks, yes: noise and looped camera feeds 100%, a machine posing as another 97%. Small stickers (40%) and frozen sensors (1 to 2%), no. |
| **B. Navigate** | Which planner should drive: search, or reinforcement learning? | Search. It scores 98 to 100% of the best possible trip on every map. The learners drop to 20 to 76% on the big maps, and one blocked cell stops almost all of them. |
| **C. Showcase** | Does it work on a moving robot? | In simulation, yes: 10 of 10 machines visited, 2% of honest machines accused, all four attacks on wheels and gyro caught after 5 to 15 seconds. |

**[All results, charts and films](docs/RESULTS.md)**

### Project A: what the detectors see

![One honest visit and eleven faked ones, judged by the detectors](media/project_a_detectors.gif)

### Project B: six planners on one map

![Six planners walk the same map at the same time](media/project_b_planners.gif)

## Problem

Inspection robots trust what they read. If someone alters a sensor value, loops a camera feed or
passes one machine off as another, a normal classifier still gives a confident answer. Real attacks
also can't be collected in advance, so a detector has to learn what normal looks like and flag
everything else.

## Approach

- **A. Inspect:** train on clean data only, then attack the detectors with logged, repeatable
  tampering and measure what they catch.
- **B. Navigate:** compare search, tabular RL and deep RL on the same maps as they get harder.
- **C. Showcase:** the best planner drives a TurtleBot in Gazebo, Project A checks each machine it
  reaches, and a monitor watches the robot's own wheels and gyro.

How the parts fit together, with diagrams: **[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)**

The decisions that shaped the project, and what they cost:

1. [Split images by unit and by time, never at random](docs/decisions/001-split-images-without-leaks.md)
2. [Learn only from clean data](docs/decisions/002-learn-only-from-clean-data.md)
3. [Two questions about a picture, two kinds of features](docs/decisions/003-two-questions-two-image-features.md)
4. [C++ only where the whole loop lives in C++](docs/decisions/004-cpp-only-where-the-loop-lives.md)
5. [Search drives the robot, not reinforcement learning](docs/decisions/005-search-drives-the-robot.md)
6. [One map file for the planners, Nav2 and Gazebo](docs/decisions/006-one-map-file-for-everything.md)
7. [Wheels for the speed, gyro for the turning](docs/decisions/007-wheels-for-speed-gyro-for-turning.md)
8. [The robot votes over a whole visit](docs/decisions/008-vote-over-a-visit.md)
9. [The sensor monitor has no Kalman filter](docs/decisions/009-monitor-without-a-kalman-filter.md)

## Limits

- Everything on the robot runs in simulation. The limits of the sensor monitor need new recordings on
  a real one.
- The machines in Gazebo are coloured boxes. Test data stands in for the robot's camera and sensors.
- Frozen sensors, slow drifts on a machine and small stickers often get through.

## Tech stack

Ubuntu 24.04 (Docker) · ROS 2 Jazzy · Gazebo Harmonic · Nav2 · C++17 · Python 3.12 ·
PyTorch (CUDA 12.6) · scikit-learn · OpenCV · Streamlit

## How to run

You need Docker Desktop, VS Code with the Dev Containers extension, and an NVIDIA GPU.

1. The dataset isn't in this repo. Put it in a folder named `dataset/` in the project root:

   ```text
   dataset/
   ├── dungeon_sensorstats.csv
   └── dungeon_images_colour80/<class>/*.png
   ```

2. Open the project in VS Code and choose **Dev Containers: Reopen in Container**.
3. In the container's terminal, train the detectors and draw the maps:

   ```bash
   python3 run_inspect.py             # all of Project A, about 10 minutes
   python3 -m navigate.maps.build     # the 30 maps, a few seconds
   ```

4. Build and start the showcase:

   ```bash
   colcon build --symlink-install
   source install/setup.bash
   ros2 launch patrol_showcase showcase.launch.py                       # an honest patrol
   ros2 launch patrol_showcase showcase.launch.py attack:=gyro_drift    # someone fakes the gyro
   ```

   `map:=corridors_20_s0` picks another map, `gui:=false` runs without windows, and the other
   attacks are `wheel_drift`, `wheel_freeze` and `gyro_freeze`.

   An attack begins 90 seconds after the robot's first move. The first start reads every picture and
   can take minutes; later starts take seconds. Press `Ctrl+C` when the patrol is done.

The rest is optional:

```bash
pytest -q                                    # every Python test
colcon test --packages-select patrol_drive   # every C++ test
python3 run_navigate.py                      # all of Project B, about an hour
python3 -m streamlit run dashboard/app.py    # results of A and B in a browser
```

`python3 run_navigate.py --skip-deep` leaves out the neural planners and takes a few minutes. It
replaces the earlier results.

## The data

Both the sensor table and the pictures come from a coursework dataset of my MSc in Robotics. Its
"machines" are fantasy creatures: an orc stands in for a CNC machine, a halfling for a PLC.
`core/schema.py` translates every name once, at the gate. So the data problems, the attacks and the
results are real, and the factory is a story around them.

Inside the container, `dataset/` also appears as a read-only folder named `DATA`, which is the name
the code looks for.

## License

[MIT](LICENSE) for the code. It doesn't cover the dataset.
