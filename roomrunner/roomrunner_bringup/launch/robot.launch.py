"""RoomRunner on the real robot (runs on the mini PC). The overhead camera runs on Mourya's laptop
(overhead.launch.py); see docs/networking.md to connect the two.

    ros2 launch roomrunner_bringup robot.launch.py port:=/dev/serial/by-id/usb-1a86_USB_Single_Serial_5B79017378-if00
    options: arm:=stub|real|act (act: picks by the ACT policy at policy:=<checkpoint>; needs the cameras it
             was trained with: the front camera, and wrist_camera_device:=/dev/v4l/by-id/... if it used the wrist)
             localization:=ekf|pf (which estimate drives the robot)  pf_params:=tuned|a04  enable_motors:=true  camera_device:=0  planner:=mock|direct|llmp  arm:=stub|real

Reused unchanged: robot_node (course), Assignment 04 camera_node, aruco_detector, odometry_node,
localization_node (in the aruco_map frame) and the Assignment 03 inverse_kinematics (EEControl) node.
"""
import math
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.conditions import IfCondition
from launch_ros.actions import Node
import yaml

ARGUMENTS = {"port": "", "enable_motors": "false", "camera_device": "0", "planner": "mock", "arm": "stub",
             "localization": "ekf", "pf_params": "tuned", "wrist_camera_device": "",
             "policy": "~/roomrunner_data/act_pick/checkpoints/last/pretrained_model",
             "start": "home", "robot_tag": "false", "map": "overhead", "robot_radius": "", "comfort": "0.25",
             "wrist_align": "false", "align_turn": "false", "pf": "true",
             "reseed": "false"}
# reseed:=true      overhead_reseed corrects the EKF's x, y from the overhead camera's view of the robot's body
#                   whenever they differ by more than 12 cm while the robot stands still (also with robot_tag)
# pf:=false         do not start the Assignment 04 particle filter (only a comparison when localization:=ekf);
#                   the mini PC's 4 cores were overloaded (load ~24) and ACT's network call took 9-11 s instead of 1
LOW = "nice -n 10"   # heavy vision nodes run at low priority: robot_node (serial bus timing) and ACT come first
# start:=home       the robot starts on the home mark (places.yaml); start:=anywhere: no start pose, the EKF
#                   starts from the first wall marker it sees (and from the robot-top tag with robot_tag:=true)
# robot_tag:=true   the robot carries a tag the overhead camera sees (objects.yaml robot_tag): the EKF is
#                   re-seeded from it when they disagree (overhead_reseed) and each stop is corrected by it
#                   (waypoint_follower align_with_overhead)
# map:=fused        EXPERIMENTAL: A* plans on the room map (overhead grid + front-camera floor rays, map_fusion);
#                   the follower faces where it drives so the front camera sees the way
# wrist_align:=true before each pick the wrist camera (arm folded) measures the object relative to the base and
#                   the base moves so it is reach.standoff straight ahead (wrist_align.yaml, calibrate_wrist)
# align_turn:=true  after stopping next to an object the base turns slowly until the object is in the middle of
#                   the front camera's picture, then picks
# robot_radius, comfort   A* robot_radius (default robot.yaml navigation.robot_radius) and comfort_distance (m)


def nodes(context):
    arg = {k: context.launch_configurations[k] for k in ARGUMENTS}
    if not arg["port"]:
        raise RuntimeError("give the motor board: port:=/dev/serial/by-id/...")
    config = os.path.join(get_package_share_directory("roomrunner_bringup"), "config")
    a4 = get_package_share_directory("aruco_localization")
    marker_map = os.path.join(a4, "config", "classroom_map.yaml")
    with open(marker_map) as f:
        marker_size = float(yaml.safe_load(f)["marker_size"])
    with open(os.path.join(config, "robot.yaml")) as f:
        robot = yaml.safe_load(f)
    cam = robot["camera_link"]
    # the front camera's lens calibration: ours (calibrate_front_camera.py) when it exists, else Assignment 04's
    front_intrinsics = os.path.join(config, "front_camera_intrinsics.yaml")
    if not os.path.exists(front_intrinsics):
        front_intrinsics = os.path.join(a4, "config", "camera_intrinsics.yaml")
    places = os.path.join(config, "places.yaml")

    actions = [
        # Robot and front camera
        # arm:=act: robot_node's 5 deg/step limit (100 deg/s at 20 Hz) made the arm lag the motion ACT was trained
        # on (lerobot-rollout has no limit); ACT then never reached the cube and never closed. 25 deg/step keeps
        # a guard against a wild command without slowing the trained motion.
        Node(package="lekiwi_ros", executable="robot_node", output="screen", parameters=[{
            "port": arg["port"], "enable_motors": arg["enable_motors"] == "true", "rate_hz": 20.0,
            "max_relative_target": 25.0 if arg["arm"] == "act" else 5.0}]),
        Node(package="aruco_localization", executable="camera_node", parameters=[{
            "device": arg["camera_device"], "frame_id": "camera",
            "intrinsics_file": front_intrinsics}]),
        Node(package="tf2_ros", executable="static_transform_publisher", arguments=[
            "--x", str(cam["x"]), "--y", str(cam["y"]), "--z", str(cam["z"]), "--pitch", str(-cam["pitch"]),
            "--frame-id", "base", "--child-frame-id", "camera_link"]),
        Node(package="tf2_ros", executable="static_transform_publisher", arguments=[
            "--roll", str(-math.pi / 2), "--yaw", str(-math.pi / 2), "--frame-id", "camera_link", "--child-frame-id", "camera"]),
        # Localization: Assignment 04 nodes, particle filter in the aruco_map frame
        Node(package="aruco_localization", executable="aruco_detector", prefix=LOW,     # measured size, robot.yaml
             parameters=[{"marker_size": float(robot.get("marker_size_effective", marker_size))}]),
        Node(package="aruco_localization", executable="odometry_node"),
        Node(package="aruco_localization", executable="localization_node", condition=IfCondition(arg["pf"]),
             parameters=[
            os.path.join(a4, "config", "localization.yaml") if arg["pf_params"] == "a04"
            else os.path.join(config, "localization_pf.yaml"), {"map_frame": "aruco_map"}]),
        Node(package="roomrunner_localization", executable="aruco_map_publisher", parameters=[{"map_file": marker_map}]),
        # the EKF alongside the particle filter, same inputs and noise settings (/ekf_pose; compared in E1)
        Node(package="roomrunner_localization", executable="ekf_localization", parameters=[{
            "localization_file": os.path.join(a4, "config", "localization.yaml"),
            "transform_file": os.path.join(config, "T_map_aruco.yaml")}]),
        # start the robot at home (places.yaml), facing as there: the filter is seeded at that pose
        Node(package="roomrunner_localization", executable="map_aruco_tf",
             parameters=[{"transform_file": os.path.join(config, "T_map_aruco.yaml"), "places_file": places,
                          "initial_place": "home" if arg["start"] == "home" else "", "source": arg["localization"]}]),
        # Control, planning, manipulation
        Node(package="roomrunner_control", executable="waypoint_follower", parameters=[{
            "min_speed": float(robot["navigation"]["min_speed"]), "max_speed": float(robot["navigation"]["max_speed"]),
            "align_with_overhead": arg["robot_tag"] == "true", "face_path": arg["map"] == "fused"}]),
        Node(package="roomrunner_planning", executable="path_planner", parameters=[{
            "robot_radius": float(arg["robot_radius"] or robot["navigation"]["robot_radius"]),
            "comfort_distance": float(arg["comfort"]),
            "grid_topic": "room_map" if arg["map"] == "fused" else "occupancy_grid",
            "unknown_cost": 1.5 if arg["map"] == "fused" else -1.0}]),
        Node(package="roomrunner_planning", executable="task_parser",
             parameters=[{"mode": arg["planner"], "places_file": places}]),
        Node(package="roomrunner_planning", executable="mission_fsm",
             parameters=[{"places_file": places, "standoff": float(robot["reach"]["standoff"]),
                          "wrist_align": arg["wrist_align"] == "true", "align_turn": arg["align_turn"] == "true"}]),
        Node(package="arm_control", executable="inverse_kinematics"),
        Node(package="roomrunner_manipulation", executable="pick_place_server", parameters=[{
            "mode": arg["arm"], "settings_file": os.path.join(config, "manipulation.yaml"),
            "fold_arm": arg["arm"] in ("real", "act"), "policy_path": os.path.expanduser(arg["policy"]),
            # ACT paced like the lerobot-rollout runs that picked (12-15 steps/s on this PC, 20 s episodes): at a
            # steady 30 steps/s the arm lagged the motion and ACT never closed the gripper
            "act_rate": 15.0, "act_steps": 300}]),
    ]
    if "true" in (arg["wrist_align"], arg["align_turn"]):
        actions.append(Node(package="roomrunner_perception", executable="wrist_objects", prefix=LOW, parameters=[{
            "settings_file": os.path.join(config, "wrist_align.yaml"),
            "intrinsics_file": front_intrinsics,
            "camera_x": float(cam["x"]), "camera_height": float(cam["z"]), "camera_pitch": float(cam["pitch"])}]))
    if "true" in (arg["robot_tag"], arg["reseed"]):
        actions.append(Node(package="roomrunner_localization", executable="overhead_reseed", parameters=[{
            "transform_file": os.path.join(config, "T_map_aruco.yaml")}]))
    if arg["map"] == "fused":         # experimental, off by default (as in sim.launch.py)
        actions.append(Node(package="roomrunner_perception", executable="map_fusion", prefix=LOW, parameters=[{
            "room_bounds": [-0.5, -2.5, 3.5, 2.0], "base_height": 0.0, "max_range": 1.0, "ego_rate": 2.0}]))
    if arg["wrist_camera_device"]:    # the camera on the gripper (ACT), the Assignment 04 camera node unchanged
        actions.append(Node(package="aruco_localization", executable="camera_node", name="wrist_camera_node",
                            parameters=[{"device": arg["wrist_camera_device"], "frame_id": "wrist_camera"}],
                            remappings=[("camera/image", "wrist_camera/image"),
                                        ("camera/camera_info", "wrist_camera/camera_info")]))
    return actions


def generate_launch_description():
    return LaunchDescription([DeclareLaunchArgument(k, default_value=v) for k, v in ARGUMENTS.items()]
                             + [OpaqueFunction(function=nodes)])
