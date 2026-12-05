# Imitation-learning pickup (owner: Sarvanagupta)

A learned pickup (LeRobot ACT, trained from leader-arm demonstrations) compared with the scripted pick
(Assignment 03 IK, `try_pick`) on positions the policy never saw. Everything is set in one file,
[`roomrunner_bringup/config/il_pick.yaml`](../../roomrunner_bringup/config/il_pick.yaml): ports, cameras,
objects, the 10 training and 5 held-out positions, episode times, evaluation trials.

Datasets and checkpoints stay out of git, in `~/roomrunner_data/`.

| Step | Where | What | Time |
| --- | --- | --- | --- |
| 1 | robot PC | setup once: calibration, ports, cameras | 20 min |
| 2 | robot PC | position mat: only for the evaluation (and `record.py --mat`) | 15 min |
| 3 | robot PC | practice: 5 throwaway episodes | 10 min |
| 4 | robot PC | record: 50 episodes per object, placed freely | about 35 min per object |
| 5 | robot PC | check the dataset | 5 min |
| 6 | Colab | train ACT | about 2 h |
| 7 | robot PC | evaluate: 30 trials ACT, 30 trials scripted | about 1 h |

Run every command here in `roomrunner/roomrunner_manipulation/il`, in the conda environment
(`conda activate ros_mujoco`), with **no ROS launch running** (LeRobot and `robot_node` cannot share the
motor board), except where step 7 says otherwise.

## 1. Setup (once)

```bash
python make_arm_calibration.py          # the arm's calibration lekiwi_arm, copied from the LeKiwi calibration
lerobot-find-port                       # unplug and replug the leader arm when asked: that is its port
lerobot-find-cameras opencv             # plug in both cameras first; note which is front and which is wrist
ls -l /dev/v4l/by-id/                   # stable names for the cameras (indexes change when replugged)
```

Fill in `il_pick.yaml`: `leader.port`, `cameras.front.path`, `cameras.wrist.path` (the `/dev/v4l/by-id/...-index0`
names). Check the leader arm moves the robot arm and both cameras show up (the window shows the camera views):

```bash
lerobot-teleoperate --robot.type=so101_follower --robot.port=<motor board> --robot.id=lekiwi_arm \
  --robot.cameras="{front: {type: opencv, index_or_path: '<front path>', width: 640, height: 480, fps: 30}, wrist: {type: opencv, index_or_path: '<wrist path>', width: 640, height: 480, fps: 30}}" \
  --teleop.type=so101_leader --teleop.port=<leader port> --teleop.id=leader --display_data=true
```

Also check that the gripper opens well wider than the object (the violet cube: 3.0 cm).

## 2. Position mat (evaluation only)

Recording does not need it any more (free placement, step 4); the held-out crosses H1 to H5 are
where the evaluation (step 7) puts the object, so both methods get the same spots.

```bash
python make_mat.py                      # -> position_mat.pdf
```

1. Measure `front_edge_x`: from the centre of the base (between the three wheels) to the robot's front
   edge, in metres. Put it in `il_pick.yaml` and make the mat again.
2. Print at **100 % (actual size)**, check the 10 cm bar with a ruler.
3. Fix the robot so it cannot roll (it must not move between episodes). Tape the mat to the floor: top edge
   against the front edge, the dashed line on the robot's axis. Put a strip of tape on the floor along the
   wheels, so you see if the robot moved.
4. Check one cross with the arm (the ROS stack, then stop it again):
   ```bash
   ros2 launch roomrunner_bringup robot.launch.py port:=<motor board> enable_motors:=true arm:=real
   ros2 topic pub --once /ik_target geometry_msgs/msg/PoseStamped "{header: {frame_id: base}, pose: {position: {x: 0.225, y: 0.0, z: 0.0}}}"
   ```
   The fingertip should stop about 3.5 cm above cross H3. If it is off along the robot's axis, correct
   `front_edge_x` and print again.

## 3. Practice

```bash
python record.py --object violet_cuboid --practice
```

Five episodes into `~/roomrunner_data/practice_pick`, to get used to the leader arm and the keys. Delete that
folder afterwards. **How to demonstrate** (the policy copies what you do, mistakes included):

- Start every episode with the arm in the **travel pose** (`manipulation.yaml` `travel_pose`: the home pose,
  folded down onto its stops, the wrist camera facing the floor; `travel_pose_check.py` shows how close you are): in a mission the arm is folded there when ACT takes over, so the policy must know that start.
- One smooth movement: over the object, open, down, close, lift about 5 cm, **hold still** until the
  episode ends. No pauses to think in the middle, no corrections if possible.
- The same strategy every time: grasp across two opposite faces (for a long cuboid: across its narrow side).
  Turn the wrist to the object's yaw.
- Keep your hands and body out of both camera views; same lighting for all sessions (no sun through a window).
- A failed or clumsy episode: **left arrow** during it records it again. Right arrow ends it early, Esc stops.

## 4. Record

```bash
python record.py --object violet_cuboid          # 50 episodes; later the other colours the same way
```

Before a session, `python travel_pose_check.py` shows live how far each leader joint is from the travel pose (OK
within 12 deg); every episode must start from that pose. Not during a session: `lerobot-record` holds the port.

**Free placement** (no mat, no tape): during each reset (15 s) put the object somewhere new in the area
`il_pick.yaml` `free_placement` (about 7 to 20 cm in front of the base's front edge, up to 12 cm left or right; the
same area as `act_region`, where ACT may pick in a mission), turned a new way, and bring the leader arm back to the
travel pose. Cover the area evenly and all orientations. The policy then learns from the cameras where the object
is, instead of a few fixed spots. All objects go into one dataset (`~/roomrunner_data/roomrunner_pick`); the
sessions are logged in `~/roomrunner_data/roomrunner_pick_episodes.csv`.

**Where to put the cube:** the timer also says where for the next episode ("cube 12 cm ahead, 4 cm left":
ahead of the base's front edge, left/right of the robot's axis), from a shuffled plan over 8, 12 and 16 cm
ahead and 8 cm right to 8 cm left; near and middle twice as often as far. A cancelled episode keeps its spot.
Turn the cube a different way each time.

**When does an episode start and end?** `record.py` shows a countdown: a status line in the terminal
(`>>> RECORDING  episode 4 of 50   12 s left`) and a large window on top, green while recording, orange
during the reset (`--no-timer-window`: terminal only). The mini PC also says "Recording episode 4" and
"Reset the environment" aloud. The times are `il_pick.yaml` `episode_time_s` (20) and `reset_time_s` (15).

Interrupted? It prints the command to go on, e.g. `python record.py --object violet_cuboid --episodes 22`.
The old fixed plan on the mat crosses is still there: `python record.py --object violet_cuboid --mat`.

**Lag and drop-outs** (what was measured on the mini PC):

- The camera window is on (raw images: compressed ones stayed black in it). `--no-display` turns it off for
  the least CPU.
- The videos are encoded during the episode (`--dataset.streaming_encoding`). Before, LeRobot encoded both
  cameras after each episode and the follower stopped following the leader for seconds.
- The cameras run in MJPG (`fourcc: MJPG` in `il_pick.yaml`): 30 fps instead of 27, and a quarter of the USB
  traffic. Two cameras in the default YUYV almost fill the shared USB 2 bus, which drops frames.
- Keep the cameras in their sockets (front: socket 1, wrist: socket 4; the paths name the socket) and plug the
  keyboard and mouse elsewhere. Close the remote desktop window while recording if you can, and run it in
  `tmux` over SSH so a dropped connection does not stop the recording.

## 5. Check

```bash
python check_dataset.py
```

Prints episodes per object, lengths and the episodes that look wrong (too short, the arm does not move, the
gripper never closes, servo glitches), and saves `~/roomrunner_data/roomrunner_pick_check.png` with the first
and last frame of both cameras (the object should be in view and held at the end). Re-record flagged episodes
for the same positions with `--start`. To drop bad ones, keep the raw dataset and write a filtered copy
before training (the episode numbers change):

```bash
lerobot-edit-dataset --repo_id team1/roomrunner_pick --root ~/roomrunner_data/roomrunner_pick \
  --new_repo_id team1/roomrunner_pick --new_root ~/roomrunner_data/roomrunner_pick_clean \
  --operation.type delete_episodes --operation.episode_indices "[3, 17]"
```

## 6. Train (Colab)

```bash
cd ~/roomrunner_data && zip -r roomrunner_pick.zip roomrunner_pick      # or the _clean copy, renamed
```

Upload the zip to Google Drive in `roomrunner/`, open [`train_act_colab.ipynb`](train_act_colab.ipynb) in
Colab with a GPU runtime and run the cells. Every checkpoint's model is copied to Drive while training
(`roomrunner/act_pick_checkpoints/<step>`), so a lost Colab session loses at most one checkpoint interval.
Then download `roomrunner/act_pick_model.zip` (the last model) and:

```bash
mkdir -p ~/roomrunner_data/act_pick/checkpoints/last/pretrained_model
unzip act_pick_model.zip -d ~/roomrunner_data/act_pick/checkpoints/last/pretrained_model
ls ~/roomrunner_data/act_pick/checkpoints/last/pretrained_model     # config.json, model.safetensors, ...
```

## 7. Evaluate

Same 30 trials for both methods: each object at each held-out cross (H1 to H5) twice, in the order of the
sheet. **Success** = the object is lifted off the mat and still held when the trial ends.

```bash
python evaluate.py sheet > sheet.txt         # print it, write 1 / 0 next to each trial
python evaluate.py act                       # ACT: one rollout per trial, the arm resets by itself
python evaluate.py score --method act        # type in the 1s and 0s from the sheet
```

Then the scripted pick, with the ROS stack (`robot.launch.py ... arm:=real`) running:

```bash
python3 evaluate.py scripted                 # runs try_pick at each cross and asks whether it held
python3 ../../../experiments/analyze.py pickup
```

Results: `experiments/data/pickup_trials.csv`; plots `experiments/plots/pickup_success_rate.png` and
`pickup_by_object.png`. The ACT rollouts are saved as videos in `~/roomrunner_data/rollout_eval_act` for the report.

## Files

| File | What |
| --- | --- |
| `il_tools.py` | plain Python: episode and evaluation plans, mat marks, episode checks, CSV log (tested in `tests/test_il_tools.py`) |
| `make_arm_calibration.py` | the arm's LeRobot calibration from the LeKiwi one |
| `make_mat.py` | the printable position mat |
| `finetune_act.py` | the command to continue training a model on a bigger dataset (keeps its image backbone) |
| `offline_check.py` | a trained model against recorded episodes, without the robot: a few degrees off = learned |
| `go_to_travel_pose.py` | moves the robot arm slowly into the travel pose before an ACT test (every try then starts there) |
| `travel_pose_check.py` | live: how far each leader joint is from the travel pose (run before a session) |
| `episode_timer.py` | the countdown `record.py` shows (terminal and window) |
| `record.py` | checks the setup, prints the placement guide (or the `--mat` plan), runs `lerobot-record` |
| `check_dataset.py` | checks a recorded dataset |
| `make_test_dataset.py` | a tiny made-up dataset in the same format, to try `check_dataset.py` and training |
| `train_act_colab.ipynb` | training on Colab |
| `evaluate.py` | the evaluation: trial sheet, ACT rollouts, scoring, scripted trials |

## Front camera only

If the wrist camera cannot be mounted, set `wrist: null` under `cameras` in `il_pick.yaml` before recording.
Everything else is the same: the policy then uses the front camera only (a bit less sure of the final grasp), and
`pick_place_server` subscribes only to the cameras the policy was trained with.

## ACT in a mission

`pick_place_server` mode `act` runs the trained policy for every pick (places stay scripted), so the mission
state machine and its interfaces do not change:

```bash
ros2 launch roomrunner_bringup robot.launch.py port:=<board> enable_motors:=true arm:=act \
    wrist_camera_device:=/dev/v4l/by-id/<wrist camera>      # leave out for a front-only policy
ros2 launch roomrunner_bringup sim.launch.py arm:=act policy:=~/roomrunner_data/test_act_policy   # the simulator
```

- The base stops with the cuboid 0.24 m ahead (`robot.yaml` `reach.standoff`, a straight final approach after
  A*): the middle of the region ACT was trained on. A cuboid outside `act_region` (`manipulation.yaml`) is not
  tried: the mission retries, so the base can stop again.
- The policy runs `act_duration` s (15) at 30 Hz from `/camera/image`, `/wrist_camera/image` and `/arm_state`, sending
  `/arm_commands`. A pick counts when its last gripper command was to close and the gripper stopped on something;
  else it is "missed" and the mission retries (3 attempts).
- Compatibility (checked): the recordings (`so101_follower`) and `robot_node` (LeKiwi) use the same units (degrees,
  gripper 0 to 100 %), the same calibration and the same joint order, so state and action pass unchanged.
- Before there is data, `python make_test_policy.py` (after `make_test_dataset.py`) makes an untrained policy in
  the same format, to try all of this; in the simulator its picks come back "missed" and the mission retries.
- `python evaluate.py act-ros` runs the ACT trials through this same path (`try_pick`), next to `evaluate.py scripted`.
