# Hardware day: moving from the simulator to the real room

Everything the real system needs measured, in the order to do it. Units: metres and degrees on the tape, written
into the configs as metres and radians unless the file says otherwise. Every frame is the **wall-marker frame**
(`map` = `aruco_map`, origin on the floor below wall marker 2, decision 10). Bring: tape measure, ruler,
masking tape, a marker pen, the A4 checkerboard, the 4 floor anchor tags (30 to 33), the tray, the cuboids.

Configs live in `roomrunner/roomrunner_bringup/config/` (rebuild `roomrunner_bringup` after editing).

## 1. The room (wall-marker frame)

| # | Measure | How | Write into |
| --- | --- | --- | --- |
| 1.1 | Wall markers still where Assignment 04 measured them | look: none moved or fell; else re-measure as in A04 | `aruco_localization/config/classroom_map.yaml` |
| 1.2 | **Home** pose: x, y, heading | a spot with at least two wall markers in the front camera's view; tape an outline of the base; heading 0 = along the x axis (out of marker 2's wall) | `places.yaml` `home` (yaw in rad). The filters start there: always start the robot on this outline |
| 1.3 | Floor anchors 30 to 33: centre x, y | lay them flat, spread over the overhead camera's view (near its corners); tape-measure each centre from below marker 2 | `overhead_camera.yaml` `anchors` |
| 1.4 | A registration check spot: x, y | a taped cross somewhere else in the room | (written down; used in 5.2) |
| 1.5 | E1 checkpoints: 3 to 5 crosses (x, y, heading) | spread over the room, headings facing walls with markers | `experiments/e1_routes.yaml` `room_loop` |
| 1.6 | Obstacle heights against the markers' lower edge | the markers must stay visible over every obstacle (the filter drifts without them) | move obstacles or markers if not |
| 1.7 | The tray: size, height, its tag (id 20) size | ruler | `objects.yaml` `tags.20.height` (floor to tag) |

## 2. The overhead camera (Mourya's laptop)

| # | Measure | How | Write into |
| --- | --- | --- | --- |
| 2.1 | Coverage | floor seen = (image width / focal length) x height by (image height / focal length) x height. A normal 1080p webcam (focal about 1400 px) at 2.25 m sees about 3.1 m x 1.7 m: use a wide-angle camera, mount it higher, or shrink the arena | `overhead_camera.yaml` `grid` (origin, width, height): only the floor it sees |
| 2.2 | Mounting height | tape, floor to lens (calibration also prints it: compare) | (check only) |
| 2.3 | Device | `ls -l /dev/v4l/by-id/` | `overhead_camera.yaml` `device` |
| 2.4 | Intrinsics | Assignment 04 checkerboard calibration with this camera | `intrinsics_file` |
| 2.5 | Anchors and empty floor | `ros2 run roomrunner_perception calibrate_overhead --config <overhead_camera.yaml>` with the floor clear: **reprojection under 3 px**, camera height within a few cm of 2.2 | written by the tool |
| 2.6 | Cuboids: length, width, height (each colour) | ruler | `objects.yaml` `colour_objects.<name>.size` [length, width] and `height` (m) |
| 2.7 | Colour ranges | all cuboids in view, the same light as for the runs: `ros2 run roomrunner_perception overhead_colour_picker --camera --write`; no hue-overlap warning | written by the tool |
| 2.8 | Check | `ros2 run roomrunner_perception overhead_debug --camera`: tape-measure one cuboid and compare (1 to 2 cm), obstacles red | adjust the obstacle threshold if needed |

## 3. Network (laptop and robot PC)

| # | Measure | How | Write into |
| --- | --- | --- | --- |
| 3.1 | Both on Tailscale, discovery server on the mini PC | docs/networking.md | the laptop's and mini PC's environment |
| 3.2 | Topics cross both ways | on the laptop `ros2 topic hz /robot_pose`; on the mini PC `ros2 topic echo --once /objects` | (check only) |
| 3.3 | Delay | `ping <other PC>`; a refresh costs about four trips. Under about 0.5 s each way is comfortable; above about 2 s a refresh hits the FSM's 10 s timeout | (check only; the simulator default is 0.3 s) |

## 4. The robot

| # | Measure | How | Write into |
| --- | --- | --- | --- |
| 4.1 | Front camera mount (x, y, z, tilt) | unchanged since Assignment 04? (0.132, 0, 0.043 m, 9.6 deg up) | `robot.yaml` `camera_link` |
| 4.2 | Base radius | centre to the furthest point of the base and wheels (the arm folded) | `robot.yaml` `navigation.robot_radius` = radius + about 0.15 m; `objects.yaml` `robot_clear_radius` = radius + about 0.1 m |
| 4.3 | Motor deadband | `ros2 topic pub -r 10 /base_commands std_msgs/msg/Float64MultiArray "{data: [0.02, 0.0, 0.0]}"`, raise 0.01 at a time until it moves | `robot.yaml` `navigation.min_speed` = that + 0.01 |
| 4.4 | Travel pose | with `arm:=real`, slowly: the folded arm clears the base and the front camera | `manipulation.yaml` `travel_pose` |
| 4.5 | Colour on the robot | coloured parts within `robot_colour_radius` (0.22 m) of the centre are ignored by the overhead; must stay below the stop distance `reach.standoff` (0.24 m) | `objects.yaml` `robot_colour_radius` |

## 5. Check runs

| # | Run | Pass |
| --- | --- | --- |
| 5.1 | `ros2 launch roomrunner_bringup robot.launch.py port:=<board> enable_motors:=true arm:=real` (mini PC) and `overhead.launch.py` (laptop), robot at home | `/robot_pose` within a few cm of home; `/objects` lists the cuboids and the tray |
| 5.2 | Drive to the check spot (1.4) and compare `/robot_pose` with the tape | a few cm. A constant shift or turn: the anchors (1.3) were measured wrong; fix them, not `T_map_aruco` |
| 5.3 | E1: `python experiments/run_e1.py --routes room_loop --runs 3 --truth tape --estimators pf:robot_pose ekf:ekf_pose` | the RMSE table (`analyze.py e1`) for the report |
| 5.4 | A mission: `ros2 topic pub --once /task_request std_msgs/msg/String "{data: 'bring the red cuboid to the tray then go home'}"` (stub picks first: `arm:=stub`) | DONE |

## 6. Manipulation (Sarvanagupta; roomrunner_manipulation/il/README.md)

| # | Measure | How | Write into |
| --- | --- | --- | --- |
| 6.1 | `grasp_z`, `grasp_offset`, `gripper_open`, `gripper_closed` | `try_pick` at ruler-measured spots | `manipulation.yaml` |
| 6.2 | `holding_min_gripper` | gripper reading (`/arm_state`, last value) closed on a cuboid and on nothing: set between | `manipulation.yaml` |
| 6.3 | `tray_slots` | drop spots on the real tray, in the tray tag's frame | `manipulation.yaml` |
| 6.4 | `reach.standoff` | the base's stop distance (0.24 m now: the middle of `act_region`); the cuboid must land 0.22 to 0.26 m in front (inside the arm's reach) | `robot.yaml` |
| 6.5 | Leader arm port, front and wrist camera paths, `front_edge_x` | `lerobot-find-port`, `lerobot-find-cameras opencv`, tape | `il_pick.yaml` |
