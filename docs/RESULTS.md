# Results

Every number comes from data that no model was trained on. How the parts work together is in
[ARCHITECTURE.md](ARCHITECTURE.md), and why they are built this way in [decisions/](decisions/).

- [Project A: can a machine's data be trusted?](#project-a-can-a-machines-data-be-trusted)
- [Project B: which planner should drive?](#project-b-which-planner-should-drive)
- [Project C: both together in Gazebo](#project-c-both-together-in-gazebo)
- [Where the numbers come from](#where-the-numbers-come-from)

---

## Project A: can a machine's data be trusted?

![One honest visit and eleven faked ones, judged by the detectors](../media/project_a_detectors.gif)

**In short:** detectors that learned from clean data only catch most strong attacks. They miss small
stickers and frozen sensors.

### Sensor readings

Trained on clean readings of seven kinds of machine, seven sensors each. Tested on 14,000 readings,
of which one in six was tampered with.

| | Random forest | SVM |
|---|---|---|
| Accuracy on clean readings | 99.8% | 100.0% |
| Accuracy on tampered readings | 70.4% | 64.6% |
| Accuracy when it may answer "suspicious" | **99.8%** | **99.3%** |
| Readings it still answers | 91% | 93% |
| False alarms on clean readings | 1.1% | 0.9% |

A wrong answer is turned into an honest "I don't know". The price is about one clean reading in a
hundred.

![Detection rate of the telemetry detectors by attack strength](../media/a4_telemetry_detection.png)

Not in the chart: missing values are always caught, and a frozen sensor almost never (1 to 2%). One
reading at a time, a frozen value looks normal.

### Camera pictures

8,018 pictures of 51 machines. Noise, stickers and hiding were tried on all 1,017 clean test pictures,
the looped feed and the other machine in random rounds.

| Attack | Caught |
|---|---|
| Noise, any strength | 100% |
| A looped camera feed | 100% |
| Another machine of the same type | 97% |
| Half of the machine hidden | 95% |
| A quarter of the machine hidden | 44% |
| An 8x8 sticker | 40% |
| A 1x1 sticker | 9%, no better than a false alarm |

![Detection rate of the camera detectors by attack strength](../media/a8_image_detection.png)

`any` is all detectors together. `dec` is deep embedded clustering, the method of the first version
of this project. It catches next to nothing, so simpler models do the work.

![False alarms on known and on new machines](../media/a8_false_alarms.png)

**The weak spot:** together, the detectors flag 10% of honest pictures of known machines and 29% of
honest new ones. Project C therefore votes over a whole visit.

### The trap in the data

With a random split, the colour features recognise the type of machine in 99.8% of the pictures. On
machines they have never seen it is 49.9%. They had learned what single machines look like, not what
a type looks like. All results here use a [split without that leak](decisions/001-split-images-without-leaks.md).

---

## Project B: which planner should drive?

![Six planners walk the same map at the same time](../media/project_b_planners.gif)

**In short:** plain search is perfect or close to it on every map. The learning planners fall behind
as corridors get narrow and maps get big, and one blocked cell stops almost all of them.

### On the map they practised on

100% is the best possible trip: all ten machines in the fewest moves.

![Score of every planner by map style and size](../media/b6_scores.png)

### When something changes

![Trips that reach the exit on a known map, with one cell blocked, and on an unseen map](../media/b6_changes.png)

Search reads the new map and plans again. The learners get no new practice, because the question was
what they still know. Networks that practise on many different maps were not tested.

### What the practice costs

| Planner | 10x10 | 15x15 | 20x20 |
|---|---|---|---|
| Search | none | none | none |
| Q-learning, table | 0.4 s | 0.7 s | 1.3 s |
| SARSA, table | 0.3 s | 0.7 s | 1.4 s |
| Q-learning, neural | 86 s | 273 s | 937 s |
| SARSA, neural | 83 s | 272 s | 739 s |

### Q-learning against SARSA

The first version of this project claimed that Q-learning visits more machines than SARSA, based on
one training on one map. With 20 trainings each, that holds in corridors (13 against 0 full visits)
and stays unclear in open rooms (13 against 9).

![How many machines the two table learners visit](../media/b4_legacy_claim.png)

<details>
<summary>More charts: the 30 maps, all routes, learning curves, one setting changed at a time</summary>

![The 30 maps](../media/b1_maps.png)
![The route of every planner on one map](../media/b6_routes.png)
![Learning curves](../media/b5_learning.png)
![What single settings change](../media/b6_knobs.png)

</details>

---

## Project C: both together in Gazebo

![The robot visits ten machines and judges each one](../media/project_c_patrol.gif)

![The gyro is faked, the monitor notices, the robot stops](../media/project_c_attack.gif)

Both films in better quality: [project_c_showcase.mp4](../media/project_c_showcase.mp4).

**In short:** the robot visits all ten machines, names the ones it can't trust, and stops when its
own sensors are faked.

### The patrol

| Map | Machines visited | Time in the simulation |
|---|---|---|
| Corridors 10x10 | 10 of 10 | 177 s |
| Corridors 15x15 | 10 of 10 | 278 s |
| Corridors 20x20 | 10 of 10 | 452 s |
| Rooms 15x15 | 10 of 10 | 169 to 173 s |

### The verdict at a machine

Test data stands in for the robot's camera, because the machines in Gazebo are coloured boxes. Each
visit has 8 pictures and 10 readings, and each attack is used at its greatest strength.

| Visits | Called suspicious after one odd sign | Called suspicious by the vote |
|---|---|---|
| honest, validation data | 25% | 0% |
| honest, test data | 46% | 2% |
| faked: readings of another type of machine | 100% | 100% |
| faked sensor: noise | 100% | 100% |
| faked sensor: drift | 84% | 56% |
| faked sensor: freeze | 51% | 6% |
| faked sensor: spike | 90% | 81% |
| faked sensor: missing values | 100% | 100% |
| faked camera: 8x8 sticker | 94% | 64% |
| faked camera: noise | 100% | 100% |
| faked camera: half hidden | 100% | 100% |
| faked camera: looped feed | 100% | 100% |
| faked camera: another machine | 98% | 97% |

The vote makes the robot believable: 2% false accusations instead of 46%. In return, weak attacks
get through more often, and a frozen sensor nearly always does.

### Faked wheels and gyro

| Attack | Alarm after | What the sensor does |
|---|---|---|
| `gyro_freeze` | 5.1 s | repeats its last value |
| `wheel_drift` | 7.5 s | grows by 0.005 m/s every second |
| `wheel_freeze` | 7.7 s | repeats its last value |
| `gyro_drift` | 9.9 to 15.2 s, three runs | grows by 0.01 rad/s every second |
| none | no alarm | |

The robot then stops within a tenth of a second. Each attack was also added to five recorded patrols
at six different moments. All 120 were caught. The slowest took 48 s: frozen wheels on a long
straight, where a frozen speed is the right speed.

### What it can't do

- The alarm limits come from simulation. A real robot needs its own clean recordings.
- Faking the wheels and the commands together would go unnoticed.

---

## Where the numbers come from

| Part | Computer |
|---|---|
| Project A | Laptop: Ryzen 7 5800H, GTX 1650 |
| Project B | Cloud machine with two CPU cores, 324 trainings in 84 minutes |
| Project C: 10x10 patrol and attacks | The laptop |
| Project C: bigger maps, the recordings behind the 120 attacks, the films | A cloud machine without a graphics card |

`run_inspect.py` and `run_navigate.py` write the same tables and charts again into `RESULTS/` and
`PLOTS/`. Everything is seeded. Training on another graphics card shifts the image results a little.
