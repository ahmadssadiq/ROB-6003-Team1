"""RoomRunner in the course MuJoCo simulator: the real localization, perception, planning and control nodes,
with a simulated robot, room and overhead camera (roomrunner_sim). Run it in the conda environment.

    ros2 launch roomrunner_bringup sim.launch.py
    ros2 launch roomrunner_bringup sim.launch.py request:="bring the red cuboid to the tray then go home"
    options: arm:=stub|real|act (picks: none, scripted with the A03 IK, or the ACT policy at policy:=<checkpoint>;
             the IK node and the wrist camera topic start with them)
             localization:=ekf|pf (which estimate drives the robot; default the EKF, better in E1)
             slam:=true (EXPERIMENTAL: EKF-SLAM next to the EKF, slam_pose; localization:=slam lets it drive)
             map:=fused (EXPERIMENTAL: room map from the overhead grid + front-camera floor rays; A* plans on it,
                    unknown floor allowed at a cost; the base faces where it drives and plans again
                    when a new obstacle blocks the way). Default map:=overhead
             room:=sim_room_fused.yaml (the demo room: one obstacle outside the overhead view, place far_corner)
             pf_params:=tuned|a04 (particle filter settings: config/localization_pf.yaml, or Assignment 04's)
             network_delay:=0.3 network_jitter:=0.1 (s each way between the overhead laptop and the robot PC)
             chase_rate:=10 (chase/image for videos, experiments/record_sim.py)  viewer:=true (MuJoCo window)  planner:=mock|direct|llmp  request:=none  odometry_noise:=0.05
    path tracking instead of a mission (trajectories.yaml):
    ros2 launch roomrunner_bringup sim.launch.py request:=none trajectory:=sim_u_lane controller:=pure_pursuit
        controller: pure_pursuit | stanley | holonomic; log: ~/roomrunner_data/tracking/<trajectory>_<controller>.csv
    ros2 launch roomrunner_bringup sim.launch.py request:=none trajectory:=sim_figure_eight start_pose:="0.8 -0.9 0"
        start_pose: "x y yaw_deg" instead of sim_room.yaml's (the figure-eight starts at the middle of the open floor)

What runs (simulator side -> the same nodes as on the real robot):
    room_sim            the course sim_node with our room added: front camera, odometry, overhead camera
    aruco_detector, odometry_node, localization_node   Assignment 04, the particle filter in aruco_map
    aruco_map_publisher, map_aruco_tf   roomrunner_localization (T_map_aruco = identity here)
    overhead_node       roomrunner_perception, pictures from overhead/image instead of a USB camera
    path_planner, task_parser, mission_fsm, waypoint_follower   planning and control
    pick_place_server   stub picks, but the arm really folds into its travel pose (fold_arm)

The simulator's overhead camera is known exactly, so its calibration files are written by
roomrunner_sim.sim_config into ~/.ros/roomrunner_sim at every start (no calibrate_overhead needed).
"""
import os

import yaml
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, OpaqueFunction, TimerAction
from launch_ros.actions import Node

ARGUMENTS = {"viewer": "false", "planner": "mock", "odometry_noise": "0.05", "chase_rate": "0", "start_pose": "",
             "network_delay": "0.3", "network_jitter": "0.1",
             "pf_params": "tuned", "localization": "ekf", "slam": "false", "map": "overhead", "room": "sim_room.yaml",
             "arm": "stub", "policy": "~/roomrunner_data/act_pick/checkpoints/last/pretrained_model",
             "request": "bring the red cuboid to the tray then go home", "trajectory": "none",
             "controller": "pure_pursuit"}
TRACKING_LOGS = os.path.expanduser("~/roomrunner_data/tracking")
OUT = os.path.expanduser("~/.ros/roomrunner_sim")


def nodes(context):
    from roomrunner_sim.sim_config import load_room, write_configs
    arg = {k: context.launch_configurations[k] for k in ARGUMENTS}
    bringup = os.path.join(get_package_share_directory("roomrunner_bringup"), "config")
    sim_share = os.path.join(get_package_share_directory("roomrunner_sim"), "config")
    a4 = get_package_share_directory("aruco_localization")
    marker_map = os.path.join(a4, "config", "sim_room_map.yaml")
    with open(marker_map) as f:
        markers = yaml.safe_load(f)
    room_file = os.path.join(sim_share, arg["room"])
    room = load_room(room_file)
    places = "places_sim_fused.yaml" if arg["room"] == "sim_room_fused.yaml" else "places_sim.yaml"
    files = write_configs(room, os.path.join(bringup, "objects.yaml"), os.path.join(sim_share, places), OUT)
    transform = os.path.join(OUT, "T_map_aruco.yaml")
    with open(transform, "w") as f:      # the simulator's world is the wall-marker frame: exactly the identity
        yaml.safe_dump({"T_map_aruco": {"x": 0.0, "y": 0.0, "yaw": 0.0}, "measured": True}, f)
    with open(os.path.join(bringup, "robot.yaml")) as f:
        standoff = yaml.safe_load(f)["reach"]["standoff"]

    actions = [
        Node(package="roomrunner_sim", executable="room_sim", output="screen", parameters=[{
            "room_file": room_file, "objects_file": os.path.join(bringup, "objects.yaml"),
            "empty_floor_file": os.path.join(OUT, "overhead_empty_floor.png"),
            "chase_rate": float(arg["chase_rate"]), "wrist_rate": 30.0 if arg["arm"] == "act" else 0.0,
            "scene": "aruco", "map_file": marker_map, "viewer": arg["viewer"] == "true",
            "start_pose": [float(v) for v in (arg["start_pose"].split() or room["start_pose"])],
            "publish_images": True, "camera": "front",
            "camera_frame": "camera", "image_width": 640, "image_height": 480,
            "odometry_noise": float(arg["odometry_noise"])}]),
        # the simulated front camera's mount (as in Assignment 04's sim launch)
        Node(package="tf2_ros", executable="static_transform_publisher", arguments=[
            "--x", "0.125", "--y", "0.0", "--z", "0.03", "--frame-id", "base", "--child-frame-id", "camera_link"]),
        Node(package="tf2_ros", executable="static_transform_publisher", arguments=[
            "--roll", "-1.5707963", "--yaw", "-1.5707963", "--frame-id", "camera_link", "--child-frame-id", "camera"]),
        Node(package="aruco_localization", executable="aruco_detector", parameters=[{
            "dictionary": markers.get("dictionary", "DICT_4X4_50"), "marker_size": float(markers["marker_size"])}]),
        Node(package="aruco_localization", executable="odometry_node"),
        Node(package="aruco_localization", executable="localization_node", parameters=[
            os.path.join(a4, "config", "localization.yaml") if arg["pf_params"] == "a04"
            else os.path.join(bringup, "localization_pf.yaml"), {"map_frame": "aruco_map"}]),
        Node(package="roomrunner_localization", executable="aruco_map_publisher", parameters=[{"map_file": marker_map}]),
        # the EKF alongside the particle filter, same inputs and noise settings (/ekf_pose; compared in E1)
        Node(package="roomrunner_localization", executable="ekf_localization", parameters=[{
            "localization_file": os.path.join(a4, "config", "localization.yaml"), "transform_file": transform}]),
        # the robot starts at home: seed the filters there (not when start_pose:= puts it somewhere else)
        Node(package="roomrunner_localization", executable="map_aruco_tf", parameters=[{
            "transform_file": transform, "places_file": str(files["places"]), "source": arg["localization"],
            "initial_place": "" if arg["start_pose"].split() else "home"}]),
        Node(package="roomrunner_perception", executable="overhead_node", output="screen", parameters=[{
            "camera_file": str(files["overhead"]), "objects_file": str(files["objects"]),
            "image_topic": "overhead/image",     # it runs on Mourya's laptop on the real system:
            "network_delay": float(arg["network_delay"]), "network_jitter": float(arg["network_jitter"])}]),
        # the base is 0.15 m in radius; the rest is margin for the particle filter's error (about 0.1 to 0.2 m)
        Node(package="roomrunner_planning", executable="path_planner", parameters=[{"robot_radius": 0.30} if
             arg["map"] != "fused" else {"robot_radius": 0.30, "grid_topic": "room_map", "unknown_cost": 1.5}]),
        Node(package="roomrunner_planning", executable="task_parser",
             parameters=[{"mode": arg["planner"], "places_file": str(files["places"])}]),
        Node(package="roomrunner_planning", executable="mission_fsm", output="screen",
             parameters=[{"places_file": str(files["places"]), "standoff": float(standoff),
                          "blocked_map": "room_map" if arg["map"] == "fused" else ""}]),
        Node(package="roomrunner_control", executable="waypoint_follower",   # map:=fused: look where it drives
             parameters=[{"face_path": arg["map"] == "fused"}]),
        Node(package="roomrunner_manipulation", executable="pick_place_server", output="screen", parameters=[{
            "mode": arg["arm"], "fold_arm": True, "settings_file": os.path.join(bringup, "manipulation.yaml"),
            "policy_path": os.path.expanduser(arg["policy"])}]),
    ]
    if arg["arm"] != "stub":                  # scripted picks and places go through the Assignment 03 IK node
        actions.append(Node(package="arm_control", executable="inverse_kinematics"))
    if arg["trajectory"] != "none":
        log = os.path.join(TRACKING_LOGS, f"{arg['trajectory']}_{arg['controller']}.csv")
        actions.append(TimerAction(period=20.0, actions=[Node(      # after the filter has found the robot
            package="roomrunner_control", executable="trajectory_follower", output="screen", parameters=[{
                "trajectories_file": os.path.join(bringup, "trajectories.yaml"), "trajectory": arg["trajectory"],
                "controller": arg["controller"], "autostart": True, "log_file": log}])]))
    if arg["request"] not in ("", "none"):
        actions.append(TimerAction(period=20.0, actions=[ExecuteProcess(   # after the filter has found the robot
            cmd=["ros2", "topic", "pub", "--once", "-w", "1", "/task_request", "std_msgs/msg/String",
                 f"{{data: '{arg['request']}'}}"], output="log")]))
    if arg["map"] == "fused":                                         # experimental, off by default
        actions.append(Node(package="roomrunner_perception", executable="map_fusion", parameters=[{
            "room_bounds": [-3.0, -2.5, 3.0, 2.5], "base_height": 0.049, "max_range": 1.2}]))
    if arg["slam"] == "true" or arg["localization"] == "slam":       # experimental, off by default
        actions.append(Node(package="roomrunner_localization", executable="slam_localization", parameters=[{
            "localization_file": os.path.join(a4, "config", "localization.yaml"), "transform_file": transform}]))
    return actions


def generate_launch_description():
    return LaunchDescription([DeclareLaunchArgument(k, default_value=v) for k, v in ARGUMENTS.items()]
                             + [OpaqueFunction(function=nodes)])
