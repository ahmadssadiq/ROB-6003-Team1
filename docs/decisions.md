# Design decisions

Agreed decisions, so the whole team builds against the same assumptions. Change them here first.

| # | Decision | Why |
| --- | --- | --- |
| 1 | Localization: reuse the Assignment 04 particle filter for the first end-to-end run; add a 2D EKF afterwards and compare odometry, PF and EKF in E1 | the PF already works on the real robot; the proposal describes an EKF |
| 2 | Manipulation uses the Assignment 03 EEControl node (`inverse_kinematics`) as it is | already integrated with ROS and the robot driver |
| 3 | Packages live in this repository under `roomrunner/`, symlinked into `~/FOR26/ros_ws/src` | one `colcon build` covers course and project packages; nothing existing moves |
| 4 | The robot body frame keeps the name `base` (not `base_link`) | the Assignment 03/04 nodes and the camera mount use `base` |
| 5 | The mini PC rides on the robot. The overhead camera plugs into Mourya's laptop, which stays still | a USB cable cannot follow the robot |
| 6 | Mourya's laptop runs the overhead pipeline (camera, occupancy grid, object poses) and sends only the results (`/occupancy_grid`, `/objects`) to the robot, not images | a few kB instead of video, so network delay does not matter |
| 7 | The overhead camera takes one frame every 10 s, and immediately when the mission FSM asks (before each plan, after each pick and place) | the camera and room are static; the map only changes when an object moves |
| 8 | Mourya's laptop runs Ubuntu with ROS 2 Jazzy, so the overhead nodes run there as normal ROS nodes. Laptop and mini PC are both on Tailscale and find each other through a Fast DDS discovery server on the mini PC (Tailscale carries no multicast). Setup: [networking.md](networking.md) | works on any network, including from home |
| 9 | Overhead camera: wide-angle 1080p USB webcam, 2 to 2.5 m above the floor, looking straight down | a 50 mm tag is still about 20 to 25 px wide from 2.5 m |
| 10 | Overhead calibration: intrinsics with the Assignment 04 checkerboard script; extrinsics from 4 ArUco anchor tags on the floor whose positions are tape-measured from wall marker 2. The overhead map frame is then the wall-marker frame, so `T_map_aruco` is the identity, measured | one frame for robot, objects and obstacles, no separate registration |
| 11 | The robot has no tag of its own: it localizes from the wall markers only (Assignment 04 particle filter). The overhead camera's obstacles, cuboids and tray are in the wall-marker frame through the floor anchors (decision 10), and it clears the robot from its grid around `/robot_pose`. E1 ground truth: tape-measured checkpoints on the robot, `/true_pose` in the simulator | the team's choice; one localization source, nothing to mount on the robot |
| 12 | Tags: dictionary `DICT_4X4_50` everywhere. Ids: walls 1, 2, 4, 7, 8 (206.5 mm); blocks 10 to 19 (50 mm, not used: see 15); tray 20 to 29 (100 mm); floor anchors 30 to 33 (150 mm); robot top 40 (100 mm) | separate id ranges; the PF ignores ids that are not in its map |
| 13 | LLM: OpenAI and Anthropic both supported behind one interface, chosen by `ROOMRUNNER_LLM_PROVIDER` in `.env`; mock mode is the default | use whichever the team has credits for |
| 14 | Simulation: `roomrunner_sim` runs the course `sim_node` unchanged, with our room added through the course scene's own marker hook in our process (obstacles, colour cuboids, tray, robot-top tag, overhead camera). The real localization, perception, planning and control nodes run on it (`sim.launch.py`); the overhead calibration is written exactly from the simulated camera | course code stays untouched; the whole stack is tested without the robot |
| 15 | The objects are 3 to 5 cuboids of different colours, without tags. The overhead camera finds them by colour (HSV range, size check, top-face plane, visible-side correction; `colour_objects.py`) to within about 1 cm, enough to drive there; ACT does the grasp from the robot's cameras | a tag small enough for a 2 cm wide cuboid is about 8 px from 2.25 m, too small to read; the colours are distinct |
| 16 | The arm folds into a travel pose (lift -95, elbow 0, wrist 95 deg) before every drive, sent by `pick_place_server` between picks | stretched out it reaches 0.42 m in front of the base; folded 0.12 m, and out of the front camera's view (checked in the simulator). **Changed Dec 2:** the natural folded-down rest (lift -97, elbow 92, wrist -97 deg), because every recorded episode starts there and the operator repeats it easily by letting the leader arm rest on its stops |
| 17 | Localization: an EKF (odometry + wall markers, the particle filter's models and noise) drives the robot; the Assignment 04 particle filter runs alongside (`localization:=pf` to switch back) with our settings (`localization_pf.yaml`, estimate mean). Both are seeded at home | E1 in the simulator, 30 checkpoints per run: EKF 3.9 / 7.5 cm (RMSE / max) against the filter's 4.2 / 8.5 cm, and 3.9 / 6.6 against 3.9 / 6.7 with the tuned filter; a whole mission 3.0 cm RMS with the EKF driving, 6.5 cm with the filter |
| 18 | Picks by ACT run inside the mission as `pick_place_server` mode `act` (places stay scripted); the base stops with the object 0.24 m ahead, after a straight final approach, inside the region ACT was trained on (`act_region`) | the mission and its interfaces stay as they are; the recordings and ROS use the same arm units, calibration and joint order; A* alone stopped 0.33 m away, outside that region |

## Open

- The camera model actually used, and its mounting height.
