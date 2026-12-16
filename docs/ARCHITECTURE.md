# Architecture

How the parts fit together, from the raw data to the moving robot. The results are in
[RESULTS.md](RESULTS.md), the reasons behind the design in [decisions/](decisions/).

- [The big picture](#the-big-picture)
- [The running robot](#the-running-robot)
- [One stop at a machine](#one-stop-at-a-machine)
- [A faked sensor](#a-faked-sensor)
- [Who imports whom](#who-imports-whom)
- [Every file and its functions](#every-file-and-its-functions)

## The big picture

```mermaid
flowchart LR
    data[("dataset/<br/>sensor table, pictures")] --> core
    subgraph core["core"]
        gate["schema: check and translate"] --> split["splits: no leaks"]
    end
    subgraph A["Project A: inspection/"]
        train["train on clean data"] --> models[("MODELS/")]
        attack["attack the test data"] --> grade["grade"]
        models --> grade
    end
    subgraph B["Project B: navigate/"]
        maps["map generator"] --> mapfile[("MAPS/<br/>.pgm + .yaml")]
        mapfile --> planners["six planners, one game"] --> compare["compare"]
    end
    subgraph C["Project C: src/"]
        world["world.py: Gazebo world"] --> robot["TurtleBot3 with Nav2"]
        robot --> inspect["inspection node"]
    end
    split --> train
    split --> attack
    mapfile --> world
    models --> inspect
    compare -. "search wins, so it drives" .-> robot
```

Three files tie the projects together:

| Contract | Made by | Used by |
|---|---|---|
| Machine names such as `CNC-F` | `core/schema.py` | all three projects |
| Map file: Nav2's format plus the machines' positions | `navigate/maps/mapfile.py` | planners, Nav2, Gazebo |
| `Verdict`: trusted or suspicious, with reasons | `inspection/verdict.py` | `inspect_node.py` |

Two rules hold everywhere. Logic is pure: values in, values out. Files, topics and printing sit in a
thin shell around it, and every file header names both. Numbers live in `params.yaml`, except those
that ROS tools read in their own format (`src/patrol_showcase/config/`) and those of Project A
(`inspection/settings.py`).

## The running robot

`ros2 launch patrol_showcase showcase.launch.py` starts this:

```mermaid
flowchart TB
    gz["Gazebo<br/>TurtleBot3"]
    trick["trickster_node<br/>can fake wheels or gyro"]
    ekf["ekf_node<br/>wheels + gyro"]
    nav["Nav2<br/>AMCL, planner, controller"]
    plan["planner_node<br/>order of the machines"]
    insp["inspect_node<br/>Project A's detectors"]
    mon["monitor_node<br/>are the sensors honest?"]
    rviz["RViz"]

    gz -- "raw/odom, raw/imu" --> trick
    trick -- "odom, imu" --> ekf
    trick -- "odom, imu" --> mon
    gz -- "scan" --> nav
    ekf -- "tf: odom to robot" --> nav
    nav -- "cmd_vel" --> gz
    nav -- "cmd_vel" --> mon
    nav -- "cmd_vel" --> trick
    plan -- "navigate_to_pose" --> nav
    plan -- "inspect" --> insp
    mon -- "nav_alarm" --> plan
    insp -- "machines, machine_camera" --> rviz
    plan -- "patrol_route" --> rviz
```

The trickster sits between Gazebo and the robot. In an honest run it passes every message on
unchanged. It reads `cmd_vel` only to start its clock with the robot's first move.

### Topics

| Topic | Type | From → to | Rate | Delay, median / 95% |
|---|---|---|---|---|
| `raw/odom` | Odometry | Gazebo → trickster | 48 Hz | 0 / 0 ms |
| `raw/imu` | Imu | Gazebo → trickster | 200 Hz | 0 / 0 ms |
| `odom` | Odometry | trickster → EKF, monitor | 48 Hz | 0 / 3 ms |
| `imu` | Imu | trickster → EKF, monitor | 200 Hz | 0 / 3 ms |
| `odometry/filtered` | Odometry | EKF | 30 Hz | 3 / 6 ms |
| `scan` | LaserScan | Gazebo → Nav2 | 5 Hz | 33 / 66 ms |
| `cmd_vel` | TwistStamped | Nav2 → Gazebo, monitor, trickster | 10 Hz | 0 / 3 ms |
| `nav_alarm` | String | monitor → planner | once, on an alarm | |
| `machines`, `machine_camera` | MarkerArray, Image | inspection → RViz | once per machine | |
| `patrol_route` | Path | planner → RViz | after every stop | |

Plus one action, `navigate_to_pose` (planner → Nav2), and one service, `inspect` (planner →
inspection). Rates and delays were measured over 85 simulated seconds of a patrol. Time advances in
steps of 3 ms there, so shorter delays show up as 0.

### From a sensor to the wheels

| Step | Time |
|---|---|
| A laser scan reaches Nav2 | 33 ms after it was taken |
| Nav2 sends the next speed | every 100 ms |
| **Age of the newest scan when a speed is sent** | **138 ms, at most 282 ms** |
| The robot drives on during that time | about 3 cm, at most 6 cm, at 0.2 m/s |

The laser is the slowest part, at 5 scans a second. Nothing in the code would make the robot react
much faster than that.

For a faked sensor, the chain after the alarm is short: 23 to 94 ms from the alarm until Nav2 stops
the robot, over six attacks on the laptop. Noticing the attack takes far longer, 5 to 15 seconds.
That is the price of a monitor that doesn't cry wolf.

## One stop at a machine

```mermaid
sequenceDiagram
    participant P as planner_node (C++)
    participant N as Nav2
    participant I as inspect_node (Python)
    participant A as Project A's detectors
    P->>P: best_order() from where the robot stands
    P->>N: navigate_to_pose(next machine)
    N-->>P: arrived
    P->>I: inspect("CNC-F")
    I->>I: visit(): 8 pictures, 10 readings
    Note over I: in 30% of the visits tamper() fakes them first
    I->>A: Inspector.inspect()
    A-->>I: Verdict with reasons
    I->>I: judge(): the vote
    I-->>P: trusted or not, and why not
    P->>P: cross it off, plan again
```

The machines in Gazebo are coloured boxes, so test data that no model was trained on stands in for
the robot's camera and sensors.

## A faked sensor

```mermaid
sequenceDiagram
    participant G as Gazebo
    participant T as trickster_node
    participant M as monitor_node
    participant P as planner_node
    participant N as Nav2
    G->>T: raw/imu, the true turning speed
    T->>M: imu, with a drift that grows
    N->>M: cmd_vel, what the robot was told
    M->>M: SensorWatch: difference, tolerance, EWMA
    Note over M: the score passes the limit
    M->>P: nav_alarm "the gyro can't be trusted any more"
    P->>N: cancel the goal
    N->>G: stop
```

`SensorWatch` has three ideas. It shifts the command by the time the motors need (`lag_s`). It allows
a bigger difference while the robot moves, and lets that tolerance shrink slowly after a turn
(`settle_s`), because the robot slides on for a moment. And it averages over `memory_s` seconds, so a
single odd reading is forgiven and a small difference that stays is not.

## Who imports whom

An arrow points from a file to a file it uses. Settings and `core/` are left out of the first two
graphs, because nearly every file uses them.

### Project A

```mermaid
flowchart LR
    subgraph telemetry["telemetry"]
        inspection_telemetry_fit_reject["fit_reject"]
        inspection_telemetry_ids["ids"]
        inspection_telemetry_models["models"]
        inspection_telemetry_reject["reject"]
        inspection_telemetry_run_attacks["run_attacks"]
        inspection_telemetry_train["train"]
    end
    subgraph vision["vision"]
        inspection_vision_clusters["clusters"]
        inspection_vision_dec["dec"]
        inspection_vision_encoder["encoder"]
        inspection_vision_features["features"]
        inspection_vision_fit_detectors["fit_detectors"]
        inspection_vision_fit_features["fit_features"]
        inspection_vision_handcrafted["handcrafted"]
        inspection_vision_ids["ids"]
        inspection_vision_outlier["outlier"]
        inspection_vision_run_attacks["run_attacks"]
        inspection_vision_sequence["sequence"]
    end
    subgraph attack["attack"]
        inspection_attack_log["log"]
        inspection_attack_telemetry["telemetry"]
        inspection_attack_trickster["trickster"]
        inspection_attack_vision["vision"]
    end
    subgraph shared["shared"]
        inspection_grade["grade"]
        inspection_verdict["verdict"]
    end
    inspection_attack_trickster --> inspection_attack_log
    inspection_attack_trickster --> inspection_attack_telemetry
    inspection_attack_vision --> inspection_attack_log
    inspection_attack_vision --> inspection_attack_trickster
    inspection_telemetry_fit_reject --> inspection_telemetry_models
    inspection_telemetry_fit_reject --> inspection_telemetry_reject
    inspection_telemetry_fit_reject --> inspection_telemetry_train
    inspection_telemetry_ids --> inspection_telemetry_models
    inspection_telemetry_ids --> inspection_telemetry_reject
    inspection_telemetry_run_attacks --> inspection_attack_log
    inspection_telemetry_run_attacks --> inspection_attack_telemetry
    inspection_telemetry_run_attacks --> inspection_attack_trickster
    inspection_telemetry_run_attacks --> inspection_grade
    inspection_telemetry_run_attacks --> inspection_telemetry_ids
    inspection_telemetry_run_attacks --> inspection_telemetry_models
    inspection_telemetry_run_attacks --> inspection_telemetry_train
    inspection_telemetry_train --> inspection_telemetry_models
    inspection_verdict --> inspection_telemetry_ids
    inspection_verdict --> inspection_telemetry_models
    inspection_verdict --> inspection_telemetry_train
    inspection_verdict --> inspection_vision_fit_features
    inspection_verdict --> inspection_vision_handcrafted
    inspection_verdict --> inspection_vision_ids
    inspection_verdict --> inspection_vision_outlier
    inspection_verdict --> inspection_vision_sequence
    inspection_vision_dec --> inspection_vision_encoder
    inspection_vision_features --> inspection_vision_encoder
    inspection_vision_features --> inspection_vision_handcrafted
    inspection_vision_fit_detectors --> inspection_vision_dec
    inspection_vision_fit_detectors --> inspection_vision_features
    inspection_vision_fit_detectors --> inspection_vision_fit_features
    inspection_vision_fit_detectors --> inspection_vision_handcrafted
    inspection_vision_fit_detectors --> inspection_vision_ids
    inspection_vision_fit_features --> inspection_vision_encoder
    inspection_vision_fit_features --> inspection_vision_features
    inspection_vision_fit_features --> inspection_vision_handcrafted
    inspection_vision_ids --> inspection_vision_clusters
    inspection_vision_ids --> inspection_vision_dec
    inspection_vision_ids --> inspection_vision_features
    inspection_vision_ids --> inspection_vision_handcrafted
    inspection_vision_ids --> inspection_vision_outlier
    inspection_vision_run_attacks --> inspection_attack_log
    inspection_vision_run_attacks --> inspection_attack_trickster
    inspection_vision_run_attacks --> inspection_attack_vision
    inspection_vision_run_attacks --> inspection_grade
    inspection_vision_run_attacks --> inspection_vision_fit_features
    inspection_vision_run_attacks --> inspection_vision_handcrafted
    inspection_vision_run_attacks --> inspection_vision_ids
    inspection_vision_run_attacks --> inspection_vision_outlier
    inspection_vision_run_attacks --> inspection_vision_sequence
```

### Project B

```mermaid
flowchart LR
    subgraph maps["maps"]
        navigate_maps_build["build"]
        navigate_maps_generate["generate"]
        navigate_maps_grid_map["grid_map"]
        navigate_maps_mapfile["mapfile"]
    end
    subgraph planners["planners"]
        navigate_search["search"]
        navigate_route["route"]
        navigate_planners_deep["deep"]
        navigate_planners_tabular["tabular"]
        navigate_planners_views["views"]
    end
    subgraph game["game"]
        navigate_world["world"]
        navigate_trip["trip"]
        navigate_stress["stress"]
    end
    subgraph comparison["comparison"]
        navigate_compare["compare"]
        navigate_knobs["knobs"]
        navigate_report["report"]
        navigate_plots["plots"]
        run_navigate["run_navigate"]
        dashboard_app["app"]
    end
    dashboard_app --> navigate_compare
    dashboard_app --> navigate_plots
    dashboard_app --> navigate_report
    dashboard_app --> run_navigate
    navigate_compare --> navigate_maps_generate
    navigate_compare --> navigate_planners_deep
    navigate_compare --> navigate_planners_tabular
    navigate_compare --> navigate_route
    navigate_compare --> navigate_stress
    navigate_compare --> navigate_trip
    navigate_compare --> navigate_world
    navigate_knobs --> navigate_compare
    navigate_knobs --> navigate_maps_generate
    navigate_maps_build --> navigate_maps_generate
    navigate_maps_build --> navigate_maps_grid_map
    navigate_maps_build --> navigate_maps_mapfile
    navigate_maps_generate --> navigate_maps_grid_map
    navigate_maps_mapfile --> navigate_maps_grid_map
    navigate_planners_deep --> navigate_planners_tabular
    navigate_planners_deep --> navigate_planners_views
    navigate_planners_deep --> navigate_trip
    navigate_planners_deep --> navigate_world
    navigate_planners_tabular --> navigate_maps_grid_map
    navigate_planners_tabular --> navigate_trip
    navigate_planners_tabular --> navigate_world
    navigate_planners_views --> navigate_world
    navigate_plots --> navigate_compare
    navigate_plots --> navigate_maps_build
    navigate_plots --> navigate_maps_grid_map
    navigate_plots --> navigate_report
    navigate_report --> navigate_compare
    navigate_route --> navigate_maps_grid_map
    navigate_route --> navigate_search
    navigate_route --> navigate_trip
    navigate_route --> navigate_world
    navigate_search --> navigate_maps_grid_map
    navigate_search --> navigate_world
    navigate_stress --> navigate_maps_grid_map
    navigate_stress --> navigate_trip
    navigate_stress --> navigate_world
    navigate_trip --> navigate_maps_grid_map
    navigate_trip --> navigate_world
    navigate_world --> navigate_maps_grid_map
    run_navigate --> navigate_compare
    run_navigate --> navigate_knobs
    run_navigate --> navigate_maps_build
    run_navigate --> navigate_maps_generate
    run_navigate --> navigate_maps_grid_map
    run_navigate --> navigate_plots
    run_navigate --> navigate_report
```

### Project C

Only the arrows that start in Project C are shown.

```mermaid
flowchart LR
    subgraph patrol_showcase["patrol_showcase"]
        patrol_showcase_grade_visits["grade_visits"]
        patrol_showcase_inspect_node["inspect_node"]
        patrol_showcase_settings["settings"]
        patrol_showcase_startup["startup"]
        patrol_showcase_visit["visit"]
        patrol_showcase_world["world"]
    end
    subgraph Project_A["Project A"]
        inspection_verdict["verdict"]
        inspection_attack_telemetry["attack/telemetry"]
        inspection_attack_vision["attack/vision"]
        inspection_vision_handcrafted["vision/handcrafted"]
        inspection_telemetry_ids["telemetry/ids"]
        inspection_vision_ids["vision/ids"]
        inspection_vision_outlier["vision/outlier"]
    end
    subgraph Project_B["Project B"]
        navigate_maps_mapfile["mapfile"]
        navigate_maps_grid_map["grid_map"]
        navigate_params["params"]
    end
    subgraph core["core"]
        core_schema["schema"]
        core_splits["splits"]
    end
    patrol_showcase_grade_visits --> inspection_verdict
    patrol_showcase_grade_visits --> navigate_params
    patrol_showcase_grade_visits --> patrol_showcase_settings
    patrol_showcase_grade_visits --> patrol_showcase_startup
    patrol_showcase_grade_visits --> patrol_showcase_visit
    patrol_showcase_inspect_node --> navigate_maps_grid_map
    patrol_showcase_inspect_node --> navigate_maps_mapfile
    patrol_showcase_inspect_node --> navigate_params
    patrol_showcase_inspect_node --> patrol_showcase_startup
    patrol_showcase_inspect_node --> patrol_showcase_visit
    patrol_showcase_settings --> navigate_params
    patrol_showcase_startup --> core_schema
    patrol_showcase_startup --> core_splits
    patrol_showcase_startup --> inspection_telemetry_ids
    patrol_showcase_startup --> inspection_verdict
    patrol_showcase_startup --> inspection_vision_ids
    patrol_showcase_startup --> inspection_vision_outlier
    patrol_showcase_visit --> core_schema
    patrol_showcase_visit --> core_splits
    patrol_showcase_visit --> inspection_attack_telemetry
    patrol_showcase_visit --> inspection_attack_vision
    patrol_showcase_visit --> inspection_verdict
    patrol_showcase_visit --> inspection_vision_handcrafted
    patrol_showcase_world --> core_schema
    patrol_showcase_world --> navigate_maps_grid_map
    patrol_showcase_world --> navigate_maps_mapfile
    patrol_showcase_world --> navigate_params
    patrol_showcase_world --> patrol_showcase_settings
```

The C++ package `patrol_drive` has no Python in it:

```mermaid
flowchart LR
    planner_node --> route --> floor_plan
    planner_node --> floor_plan
    trickster_node --> sensor_fakes
    monitor_node --> sensor_watch
    route_test --> route
    sensor_test --> sensor_fakes
    sensor_test --> sensor_watch
```

## Every file and its functions

Functions whose names start with `_` are helpers inside one file and are left out. Tests sit next to
the file they test, as `test_<name>.py` or `<name>_test.cpp`.

### core

| File | Job | Classes and functions |
|---|---|---|
| `core/config.py` | Every path, the seed and the split sizes | `SplitConfig`, `TelemetryModelConfig`, `RejectConfig` |
| `core/schema.py` | The data gate: checks and translates the raw files, lists every picture | `SchemaError`, `AssetClass` (`prefix`), `SubClass`, `GateReport` (`summary`), `Telemetry`, `label_subclasses`, `load_telemetry`, `UnitId`, `ImageRecord` (`asset_class`), `parse_image_name`, `read_image`, `build_image_index`, `find_duplicates`, `index_table`, `main` |
| `core/splits.py` | Splits without leaks, and a fingerprint for each | `LeakError`, `check_disjoint`, `RowSplit`, `split_telemetry`, `check_row_split`, `ImageSplit`, `choose_new_units`, `split_images`, `check_image_split`, `fingerprint`, `main` |

### Project A: inspection

| File | Job | Classes and functions |
|---|---|---|
| `run_inspect.py` | Runs all of Project A | `main` |
| `inspection/verdict.py` | One answer per machine from both detectors; Project C uses this | `Status`, `Verdict`, `Inspector` (`load`, `inspect`), `main` |
| `inspection/settings.py` | Strengths, sizes and limits of Project A | `TelemetryAttackConfig`, `FeatureConfig`, `EncoderConfig`, `DecConfig`, `DetectorConfig`, `CameraAttackConfig`, `Bar` |
| `inspection/grade.py` | Detection rate, false alarms, delay | `summary`, `by_attack`, `by_episode` |
| `inspection/plots.py` | Charts of Project A | `draw_telemetry`, `draw_images`, `draw_false_alarms`, `main` |
| `inspection/telemetry/fit_reject.py` | Sets that limit on validation data and grades it | `SplitMismatchError`, `run`, `to_markdown`, `main` |
| `inspection/telemetry/ids.py` | The telemetry detector: model plus limit | `TelemetryIDS` (`load`, `screen`) |
| `inspection/telemetry/models.py` | Random forest and SVM on seven sensors | `ModelKind`, `NotFittedError`, `check_features`, `TelemetryModel` (`classes`, `fit`, `predict_proba`, `predict`, `save`, `load`) |
| `inspection/telemetry/reject.py` | The "suspicious" answer for readings the model is unsure about | `top_confidence`, `Calibration`, `calibration`, `fit_threshold`, `Decisions` (`trusted`, `suspicious_rate`), `apply_reject`, `grade` |
| `inspection/telemetry/run_attacks.py` | Attacks the telemetry detector and grades it | `attack_test_rows`, `grade_model`, `run`, `to_markdown`, `main` |
| `inspection/telemetry/train.py` | Trains and grades both on clean data | `model_path`, `evaluate`, `to_markdown`, `run`, `main` |
| `inspection/vision/clusters.py` | What normal looks like: one Gaussian per machine, a mixture per type | `NotFittedError`, `UnitCheck` (`fit`, `known_units`, `score`), `TypeCheck` (`fit`, `score`) |
| `inspection/vision/dec.py` | Deep embedded clustering, kept for comparison | `soft_assign`, `target`, `DecModel` (`forward`), `fit_dec`, `predict`, `score`, `save`, `load` |
| `inspection/vision/encoder.py` | Small contrastive encoder for shapes, trained without labels | `pick_device`, `Encoder` (`forward`), `augment`, `nt_xent`, `train_encoder`, `embed`, `save`, `load` |
| `inspection/vision/features.py` | Feature spaces (scaling, PCA) and their grades | `Kind`, `raw`, `fit_space`, `FittedFeatures` (`fit`, `transform`, `save`, `load`), `matched_accuracy`, `bar_grades` |
| `inspection/vision/fit_detectors.py` | Fits the picture checks on clean data | `load_part`, `run`, `to_markdown`, `main` |
| `inspection/vision/fit_features.py` | Trains the encoder and compares the features | `run`, `to_markdown`, `main` |
| `inspection/vision/handcrafted.py` | Colour and HOG features, foreground crop | `load_images`, `foreground`, `colour_histogram`, `hog_features`, `grey_crops` |
| `inspection/vision/ids.py` | The camera detector: all picture checks together | `Detector`, `VisionIDS` (`fit`, `score`, `set_alarms`, `flags`, `save`, `load`) |
| `inspection/vision/outlier.py` | Where an alarm line goes | `fit_threshold`, `Alarm` (`checked`, `flags`) |
| `inspection/vision/run_attacks.py` | Attacks the camera detector and grades it | `visits`, `stream_ids`, `replay_alarm`, `flag_frames`, `sweep`, `smallest_caught`, `run`, `to_markdown`, `main` |
| `inspection/vision/sequence.py` | Catches a looped camera feed | `small`, `replay_scores` |
| `inspection/attack/log.py` | The list of every change, checked in both directions | `Channel`, `TamperLogError`, `TamperRecord`, `check_logged`, `to_table`, `save` |
| `inspection/attack/telemetry.py` | Noise, drift, freeze, spike, missing | `sensor_scale`, `noise`, `drift`, `freeze`, `spike`, `missing` |
| `inspection/attack/trickster.py` | Decides when and where an attack happens | `Episode`, `TamperedStreams`, `make_streams`, `plan_episodes`, `tamper_telemetry`, `main` |
| `inspection/attack/vision.py` | Patch, noise, occlusion, replay, impersonation | `patch`, `noise`, `occlusion`, `replay`, `impersonation`, `TamperedFrames`, `tamper_camera` |

### Project B: navigate

| File | Job | Classes and functions |
|---|---|---|
| `run_navigate.py` | Runs all of Project B | `pick_routes`, `build_maps`, `compare`, `save_knobs`, `knobs`, `report`, `main` |
| `navigate/compare.py` | Trains and grades every planner on the same maps | `Planner`, `Trial`, `Job`, `Grade` (`score`), `Outcome`, `Skill`, `settled_after`, `list_jobs`, `make_world`, `prepare`, `grade`, `run_job`, `run_all`, `save_outcomes`, `load_outcomes` |
| `navigate/fakes.py` | Tiny maps and results for the tests | `tiny_world`, `quick_params`, `fake_outcome`, `fake_knobs` |
| `navigate/knobs.py` | Changes one setting at a time | `turn_knob`, `count_machines`, `run_knobs` |
| `navigate/maps/build.py` | Writes the 30 maps and a preview | `map_name`, `to_colours`, `draw_preview`, `main` |
| `navigate/maps/generate.py` | One seed gives one map, with rooms or corridors | `MapStyle`, `inner_bounds`, `carve_spine`, `opens_room`, `grow_floor`, `place_assets`, `generate_map` |
| `navigate/maps/grid_map.py` | A map that can't be broken: every machine can be reached | `MapError`, `Cell`, `Asset`, `parse_unit`, `neighbours`, `reachable`, `GridMap` (`size`), `to_text` |
| `navigate/maps/mapfile.py` | Saves and loads Nav2's map format | `cell_to_xy`, `to_pixels`, `from_pixels`, `to_metadata`, `from_metadata`, `save_map`, `load_map` |
| `navigate/params.py` | Reads `params.yaml` into checked objects | `MapParams` (`pixels_per_cell`), `WorldParams`, `TabularParams`, `DeepParams`, `CompareParams`, `ChartParams`, `Params`, `parse_map_params`, `parse_params`, `load_map_params`, `load_params` |
| `navigate/planners/deep.py` | The same two learners with a neural network | `Batch`, `Memory` (`add`, `draw`), `LearnedNet`, `next_values`, `explore_rate`, `build_net`, `train_net`, `net_chooser` |
| `navigate/planners/tabular.py` | Q-learning and SARSA with a table | `Rule`, `Learned`, `next_value`, `best_action`, `train_table`, `table_chooser` |
| `navigate/planners/views.py` | The four pictures a network sees | `MapViews` (`places`, `look`) |
| `navigate/plots.py` | Charts of Project B | `draw_shares`, `score_chart`, `change_chart`, `learning_chart`, `legacy_chart`, `knob_chart`, `draw_route`, `route_chart` |
| `navigate/report.py` | Writes the comparison as tables | `on_shared_maps`, `to_table`, `exit_shares`, `in_order`, `mean_scores`, `full_visits`, `first_break`, `markdown`, `effort`, `settling`, `write_report` |
| `navigate/route.py` | Order of the machines: nearest first, or the exact best | `walk_through`, `nearest_first`, `best_order` |
| `navigate/search.py` | Dijkstra and A* | `Walk`, `no_estimate`, `manhattan`, `shortest_path`, `dijkstra`, `a_star` |
| `navigate/stress.py` | Blocks one cell of a route | `block_one_cell` |
| `navigate/trip.py` | Lets a planner walk and records the trip | `Trip` (`moves`, `bumps`), `take_trip` |
| `navigate/world.py` | The rules of the game: one move, its reward, the end | `Action`, `Ending`, `State`, `Transition`, `World` (`reset`, `step`, `exit_bonus`) |
| `dashboard/app.py` | Shows the saved results in a browser; works nothing out | `read_trips`, `show_charts`, `show_routes`, `main` |

### Project C: src/patrol_showcase (Python)

| File | Job | Classes and functions |
|---|---|---|
| `patrol_showcase/grade_visits.py` | Measures false alarms and catches of the vote | `grade`, `to_markdown`, `main` |
| `patrol_showcase/inspect_node.py` | ROS node: answers "can this machine be trusted?" | `to_markers`, `InspectNode` (`inspect`, `show`), `main` |
| `patrol_showcase/settings.py` | Hands the numbers in `params.yaml` to the launch files | `SimSettings`, `read_section`, `load_sim_settings` |
| `patrol_showcase/startup.py` | Loads Project A in seconds instead of minutes | `look_at_files`, `read_images`, `load_inspector` |
| `patrol_showcase/visit.py` | One visit: what the robot measures, how it is faked, the vote | `Visit`, `VisitSettings`, `Archive` (`take_frames`, `take_readings`, `visit`, `look_alike`), `tamper`, `judge` |
| `patrol_showcase/world.py` | Builds the Gazebo world from a map file | `Block`, `merge_walls`, `machine_spot`, `start_pose`, `paint`, `box`, `to_sdf`, `make_world` |

Launch files build on each other: `sim` (Gazebo and the robot), `nav` (adds Nav2), `patrol` (adds
the planner and the inspection), `showcase` (adds the trickster and the monitor).

### Project C: src/patrol_drive (C++17)

| File | Job | Classes and functions |
|---|---|---|
| `floor_plan` | Reads the map file | `Cell`, `Machine`, `FloorPlan`, `load_floor_plan` |
| `route` | Distances and the best order (Held-Karp) | `count_moves`, `best_order` |
| `planner_node` | Sends the robot from machine to machine, stops it on an alarm | `PlannerNode` |
| `sensor_fakes` | The four sensor attacks | `Fake`, `to_fake`, `fake_speed` |
| `trickster_node` | Passes the wheels and the gyro on, honest or faked | `TricksterNode` |
| `sensor_watch` | Scores how far a sensor is from the command | `WatchRules`, `SensorWatch` (`on_command`, `on_reading`, `score`, `is_fake`) |
| `monitor_node` | Watches both sensors and raises the alarm | `MonitorNode` |

### Project C: src/patrol_interfaces

`Inspect.srv`: the name of a machine in; trusted or not, and the reasons, out.
