# Where each owner starts

Every module has its logic in plain Python (tested with `python3 -m pytest`, no ROS needed) and a thin ROS
node around it. `ros2 launch roomrunner_bringup stubs.launch.py` runs a whole mission with fake data.

| Owner | Plain-Python logic (tests) | ROS nodes | Next steps |
| --- | --- | --- | --- |
| Ahmad (planning) | `astar.py`, `fsm.py`, `mission.py`, `validator.py`, `llm_planner.py`, `pddl.py`, `mock_parser.py` | `path_planner`, `task_parser`, `mission_fsm` (on `fsm.py` + `mission.py`: RETRY, localization watchdog, `/refresh_map`) | try `planner:=direct` and `llmp` with a key; run E2 with a key (see below); real-robot run |
| Mourya (perception) | `overhead_geometry.py` (homography, occupancy), `overhead_camera.py` (camera pose, tags at their height), `overhead_pipeline.py` (one frame to objects, robot, grid), `colour_objects.py` (untagged cuboids by colour), `synthetic.py` (test pictures) | `overhead_node`, `calibrate_overhead`, `overhead_debug`, `overhead_colour_picker`, `fake_overhead` | mount the camera and check its view covers the room (below); intrinsics; anchors 30 to 33; measure tag heights in `objects.yaml`; empty-floor image; tune the obstacle threshold with `overhead_debug` |
| Mourya (localization) | `transform2d.py` (incl. `fit_rigid`), `pose_check.py` (fit `T_map_aruco`, PF vs overhead monitor) | `map_aruco_tf`, `aruco_map_publisher`, `pose_monitor`, `measure_t_map_aruco`, `fake_robot` | measure `T_map_aruco` with `measure_t_map_aruco` (4 to 6 spots); watch `/localization_check` during runs; then the EKF |
| Mourya (control) | `controller.py` (incl. min speed, acceleration limit, overhead correction), `sim_base.py` (simulated base) | `waypoint_follower` (with overhead alignment) | tune offline with `python3 -m roomrunner_control.sim_base`, then on the real base: measure the motor deadband and set `min_speed`; check the stops with the overhead camera |
| Sarvanagupta (manipulation) | `grasp.py` (map to base, reach, phases, IK check, holding check, tray slots, grasp offset) | `pick_place_server` (stub / real via the Assignment 03 IK node), `try_pick` | tune `grasp_z`, `grasp_offset`, gripper values and `holding_min_gripper` with `try_pick`; measure grasp heights and gripper values (`manipulation.yaml`); scripted pick with the base stopped; demonstrations and ACT (`roomrunner_manipulation/il/README.md`) |
| Everyone (experiments) | `experiments/metrics.py` (RMSE, SR) | `experiments/log_poses.py` | fill the CSVs, then `python3 experiments/analyze.py e1 / e2 / pickup` |

Placeholders to measure (all marked in their config files): `T_map_aruco.yaml`, `overhead_camera.yaml`,
`objects.yaml` (tag heights, robot clearing radius), `places.yaml`, `manipulation.yaml`.

## Overhead camera: mounting and calibration

1. **Check the view first.** The camera sees a floor patch of about (image width / focal length) x height
   by (image height / focal length) x height. A normal 1080p webcam (focal length about 1400 px) at 2.25 m
   sees only about 3.1 m x 1.7 m, so the room needs a wide-angle camera (about 1000 px or less), a higher
   mount, or a smaller arena. Cells the camera cannot see are -1 (blocked) in the grid.
2. **Intrinsics** with the Assignment 04 checkerboard script; set `intrinsics_file`. Without them the tag
   heights are ignored and the robot-top tag lands up to about 0.2 m off near the edges.
3. **Anchors** 30 to 33 flat on the floor, centres tape-measured from below wall marker 2, then
   `ros2 run roomrunner_perception calibrate_overhead --config <overhead_camera.yaml>`. It prints the camera
   height (compare with a tape) and the reprojection error (under about 3 px; more means a bad measurement).
4. **Colour cuboids** (the objects have no tags; `colour_objects.py`): put every cuboid in view, then
   `ros2 run roomrunner_perception overhead_colour_picker --camera --write` and drag a box inside each top
   face. It warns when two colours overlap in hue (pick colours far apart: red, yellow, green, blue, violet)
   and saves `overhead_colours.png` with what it finds. Measure each cuboid's `size` and `height` in
   `objects.yaml`. The same room light as on the day of the runs.
5. **Check** with `ros2 run roomrunner_perception overhead_debug --camera`: tape-measure one block and compare,
   obstacles red, the robot not red. `overhead_debug --synthetic` shows what a good result looks like.

## Localization: wall markers only

The robot has no tag of its own (decision 11): it localizes from the wall markers (Assignment 04 particle
filter), and everything the overhead camera sees (obstacles, cuboids, tray) is already in the wall-marker frame
through the floor anchors, so `T_map_aruco` is the identity by construction (decision 10).

1. **Check the registration** once: drive the robot onto a taped spot whose position you measured from wall
   marker 2, and compare `/robot_pose` with the tape (a few cm is good). If it is off by a constant shift or
   turn, the anchors were measured wrong: fix them in `overhead_camera.yaml`, not `T_map_aruco`.
2. **Keep markers in view**: the filter drifts on odometry when no wall marker is seen (the simulator showed it
   behind tall obstacles). Plan routes and the robot's resting headings facing markers.
3. The overhead node clears the robot from the obstacle grid around `/robot_pose` (it is not in the empty-floor
   picture) and publishes nothing until a pose arrives, so the robot is never mistaken for an obstacle or a
   cuboid. `/robot_pose` must reach Mourya's laptop over the network (docs/networking.md).
4. Only with a temporary tag on the robot (`robot_tag` in objects.yaml): `measure_t_map_aruco` and
   `pose_monitor` (re-seed the filter from the overhead camera) work again; they are not launched otherwise.

## Control: tuning and the final alignment

1. **Offline:** `python3 -m roomrunner_control.sim_base` drives a test route on a simulated base (lag, motor
   deadband, pose delay) for a few gain settings and prints time, final error and distance driven. Change
   `FOLLOWER` / `BASE` in `sim_base.py` to try others.
2. **Deadband on the real base:** send small commands (`ros2 topic pub /base_commands ...`) and find the
   slowest speed that still moves the robot; set `min_speed` a little above it.
3. **Alignment with the overhead camera** (`align_with_overhead`) needs a tag on the robot, so it is off: the stop
   accuracy is the particle filter's (2 to 6 cm in the simulator). The arm folds into its travel pose before
   every drive (`fold_arm`, decision 16).
4. `/robot_pose` now comes at 20 Hz from TF (filter correction times live odometry), so the follower never steers
   on a pose that is seconds old; if it gets older than 0.5 s anyway, the follower stops and waits.

## Manipulation: tuning the scripted pick

1. **Build in the conda env, without `--symlink-install`** (as for the course packages): then the nodes start
   with the conda `python3`, and `pick_place_server` can import the Assignment 03 IK (it needs MuJoCo through
   `lekiwi_sim`) to check every phase before moving. Otherwise it warns and only the IK node's refusal is caught.
2. Start the robot with `arm:=real`, put a block at a ruler-measured spot in front of the robot, then
   `ros2 run roomrunner_manipulation try_pick --x 0.25 --y 0.0 --place`. The server reads `manipulation.yaml`
   again for every goal: edit `grasp_z`, `grasp_offset` (the block must end up between the jaws, not under the
   fingertip), `gripper_open` / `gripper_closed`, and try again.
3. **Holding check:** note the gripper reading (`ros2 topic echo /arm_state`, last value) with a block held and
   with nothing; set `holding_min_gripper` between the two. A miss then fails the pick and the mission retries.
4. **Reach:** with the Assignment 03 IK, finger-down targets reach about 0.30 m in front of the base at grasp
   height, less for the hover phase. `standoff` (robot.yaml, 0.24 m) puts the cuboid there: after the A*
   drive the mission drives the last bit straight (A* alone stopped 0.33 m away: the target is an obstacle too).
6. **ACT in a mission:** `arm:=act` (robot or sim launch): picks by the trained policy, places scripted
   (`roomrunner_manipulation/il/README.md`, "ACT in a mission").
5. **Tray:** `tray_slots` are drop spots in the tray tag's frame; a slot with another object within
   `slot_clearance` is skipped. `stub_fail_rate` (stub mode) makes picks miss to try the mission's RETRY.

## Running E2 (language tasks)

The 20 requests are in `experiments/e2_requests.yaml` (1 to 4 steps, five of each, direct and indirect wording),
each with its goal as PDDL facts. A trial succeeds when the plan is valid and ends in exactly that goal
(`roomrunner_planning/goal_check.py`). The scene there must match the room during the run.

```bash
python3 experiments/run_e2.py --planners mock direct llmp          # offline: planning only, key from .env
python3 experiments/run_e2.py --ros --planners direct llmp --confirm   # on the launched system
python3 experiments/analyze.py e2                                   # SR overall and by step count
```

The mock parser is the baseline: it solves the 14 direct requests and none of the 6 indirect ones.

## Simulation (no robot)

```bash
conda activate ros_mujoco
ros2 launch roomrunner_bringup sim.launch.py viewer:=true
```

The course simulator with our room (`roomrunner_sim/config/sim_room.yaml`): three cuboids, the tray, two low
obstacles and an overhead camera 2.5 m above a 4 m x 3 m arena (no tag on the robot, as on the real one). The real
nodes run on it: the Assignment 04 particle filter on the simulated front camera, `map_aruco_tf`, `overhead_node`
(pictures from `overhead/image`), the planner, the mission FSM and the follower; picks are stubs. 20 s after
the start it sends "bring the red cuboid to the tray then go home" (`request:=none` to send your own).
`/true_pose` is the simulator's ground truth, for checking the filter (E1 in simulation).

Things the simulator taught us, which hold for the real robot too:
- Wall markers must stay visible over the obstacles (in the sim they are lower than the markers); behind a tall
  obstacle the filter drifts on odometry alone.
- `robot_radius` (path_planner) must cover the base (0.15 m) plus the filter's error: 0.30 m in the sim.
- The arm, stretched out, reaches 0.42 m in front of the base: it folds into `travel_pose` before every drive.

## Path tracking (lane following)

`trajectory.py` makes smooth reference paths (`roomrunner_bringup/config/trajectories.yaml`), `tracking.py` holds
three controllers, `trajectory_follower` runs one on `/robot_pose`:

| Controller | Idea | Commands |
| --- | --- | --- |
| `pure_pursuit` | steer toward the path point `lookahead` m ahead: curvature = 2 sin(alpha) / lookahead | forward + turn (car-like) |
| `stanley` | turn = k_heading (heading error - atan(k_cross e / (v + v_soft))) | forward + turn (car-like) |
| `holonomic` | along the tangent, strafe -k_cross e back to the path, turn to the path heading | forward + left + turn (omni base) |

All three slow down in curves (lateral acceleration limit) and stop at the end; the robot first turns on the spot
to the path's start heading.

```bash
python3 -m roomrunner_control.sim_base tracking            # offline: the simple base model
ros2 launch roomrunner_bringup sim.launch.py request:=none trajectory:=sim_u_lane controller:=pure_pursuit
ros2 launch roomrunner_bringup sim.launch.py request:=none trajectory:=sim_figure_eight start_pose:="0.8 -0.9 0"
python3 experiments/analyze.py tracking                     # plots from ~/roomrunner_data/tracking/*.csv
```

First results, cross-track error against the simulator's true pose (RMS / max, cm):

| | pure pursuit | Stanley | holonomic |
| --- | --- | --- | --- |
| offline base model, U lane | 0.7 / 2.1 | 1.1 / 3.3 | 0.1 / 0.5 |
| MuJoCo, U lane (4.2 m) | 3.0 / 7.8 | 3.2 / 8.2 | 3.1 / 7.9 |
| MuJoCo, figure-eight (3.0 m) | 4.4 / 8.7 | 7.5 / 16.5 | 4.4 / 9.7 |

In MuJoCo the controllers steer by the particle filter's estimate, which is a few cm off and jumps at each
marker update; pure pursuit's lookahead smooths those jumps, Stanley and holonomic react to them (the wiggles in
the plots). Stanley overshoots in the figure-eight's tight loops: its gains need tuning for the real base.

## E1: localization accuracy

Routes of checkpoints are in `experiments/e1_routes.yaml`. `run_e1.py` drives them with the real planner and
follower and, at every checkpoint (robot standing still) and every 0.1 s, compares odometry alone (re-zeroed at
each run's start, so it starts right and drifts) and the wall-marker particle filter with the ground truth.

```bash
ros2 launch roomrunner_bringup sim.launch.py request:=none                  # simulator: truth = /true_pose
python experiments/run_e1.py --routes sim_loop sim_east --runs 3
python experiments/run_e1.py --routes room_loop --runs 3 --truth tape     # real robot: type the tape measurement
python3 experiments/analyze.py e1                                          # RMSE per route, error over time
```

On the real robot: tape the checkpoints on the floor (measured from wall marker 2), start at home, and at each
stop measure the base centre. An EKF (or any estimator publishing a PoseStamped in the map frame) is compared by
adding `--estimators pf:robot_pose ekf:ekf_pose`.

Results in the simulator (RMSE / max at 30 checkpoints, cm): odometry 10.4 / 39.0, particle filter 4.2 / 8.5,
EKF 3.9 / 7.5; with the tuned filter (estimate mean) 3.9 / 6.7 against the EKF's 3.9 / 6.6. The EKF now drives the
robot (decision 17). Each launch draws a new odometry error in the simulator, so compare estimators within a run.
With accurate odometry both estimators still sit about 4 cm off: a floor from the marker measurements themselves.
