# Autonomous Navigation Security

> **Status:** 🚧 Work in progress. Projects A and B are finished; Project C runs and is being tested.

**Goal:** An inspection robot that patrols a factory, checks every machine it reaches, and notices
when a machine's sensor data or camera image has been tampered with.

## Problem

Inspection robots trust what they read. If someone alters a sensor value, loops a camera feed or
passes one machine off as another, a normal classifier still gives a confident answer. Real attacks
also can't be collected in advance, so a detector has to learn what normal looks like and flag
everything else.

## Planned approach

- **A. Inspect:** train on clean data only, then attack the detectors with logged, repeatable
  tampering and measure what they catch.
- **B. Navigate:** compare search, tabular RL and deep RL on the same maps as they get harder.
- **C. Showcase:** the best planner drives a TurtleBot in Gazebo, and Project A checks each machine
  it reaches.

## Roadmap

**Project A: Inspect**

- [x] Core: data gate and leak-proof splits
- [x] A1, A2: telemetry models with a "suspicious" bucket
- [x] A3, A4: telemetry attacks and grading
- [x] A5, A6: image features and detectors
- [x] A7, A8: camera attacks and grading

**Project B: Navigate**

- [x] B1: map generator
- [x] B2, B3: rules of the game, A* and Dijkstra
- [x] B4, B5: Q-learning and SARSA, then their deep versions
- [x] B6, B7: comparison and results viewer

**Project C: Showcase**

- [x] C1, C2: Gazebo world and Nav2
- [x] C3, C4: planner node and inspection node
- [x] C5: spoofed odometry and IMU detection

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
3. In the container's terminal:

   ```bash
   pytest -q                 # run every test
   python3 run_inspect.py    # run all of Project A; writes MODELS/, PLOTS/ and RESULTS/
   python3 run_navigate.py   # run all of Project B (about an hour); also writes MAPS/
   python3 -m streamlit run dashboard/app.py    # look at the results in a browser
   ```

   `python3 run_navigate.py --skip-deep` leaves out the neural planners and takes a few minutes. It
   replaces the earlier results.

4. Build and start the showcase. It needs the models of Project A and the maps of Project B:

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

Inside the container, `dataset/` also appears as a read-only folder named `DATA`, which is the name
the code looks for.
