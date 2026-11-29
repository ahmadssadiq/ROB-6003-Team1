"""Trajectory follower: drives the base along a reference trajectory with a path-tracking controller (tracking.py)
and logs how well it stays on it.

    ros2 run roomrunner_control trajectory_follower --ros-args -p trajectories_file:=<trajectories.yaml> \
        -p trajectory:=sim_u_lane -p controller:=pure_pursuit
    ros2 service call /follow_trajectory std_srvs/srv/Trigger      # start (or autostart:=true)

Subscribes:
    robot_pose      geometry_msgs/PoseStamped (map): what the controller steers by
    true_pose       geometry_msgs/PoseStamped (map): the simulator's ground truth, only logged (if it exists)
Publishes:
    base_commands   std_msgs/Float64MultiArray [forward m/s, left m/s, turn deg/s]
    trajectory      nav_msgs/Path (map, latched): the reference, for RViz
    tracking_error  std_msgs/Float64MultiArray [cross-track error m, heading error rad] while tracking
Service:
    follow_trajectory  std_srvs/Trigger: start following (fails if already running)
Parameters:
    trajectories_file, trajectory    the reference (trajectories.yaml and a name in it)
    controller      pure_pursuit (default), stanley or holonomic
    max_speed, lookahead, k_heading, k_cross, max_lateral_accel   controller settings (tracking.DEFAULTS)
    min_speed, max_accel, max_turn_accel, pose_timeout             as in waypoint_follower
    autostart       start by itself once a pose arrives (default false)
    log_file        CSV with t, pose, true pose and both cross-track errors (default "": no log)

The robot first turns on the spot to the trajectory's start heading, then tracks it to the end and stops.
Run it when the waypoint follower is idle: both publish base_commands.
"""
import csv
import math
import threading
import time
from pathlib import Path as File

import rclpy
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Path as PathMsg
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from std_msgs.msg import Float64MultiArray
from std_srvs.srv import Trigger

from roomrunner_control.controller import limit_acceleration, wrap, with_min_speed
from roomrunner_control.tracking import DEFAULTS, Tracker
from roomrunner_control.trajectory import load_trajectory

RATE_HZ = 20.0
LATCHED = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)


def yaw_of(q):
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))


def pose_of(msg):
    return msg.pose.position.x, msg.pose.position.y, yaw_of(msg.pose.orientation)


class TrajectoryFollower(Node):
    def __init__(self):
        super().__init__("trajectory_follower")
        for name, default in [("trajectories_file", ""), ("trajectory", "sim_u_lane"), ("controller", "pure_pursuit"),
                              ("min_speed", 0.03), ("max_accel", 0.3), ("max_turn_accel", 1.5), ("pose_timeout", 0.5),
                              ("autostart", False), ("log_file", "")] + [(k, float(v)) for k, v in DEFAULTS.items()]:
            self.declare_parameter(name, default)
        p = lambda name: self.get_parameter(name).value
        self.path = load_trajectory(p("trajectories_file"), p("trajectory"))
        self.params = {k: p(k) for k in DEFAULTS}
        self.lock = threading.Lock()
        self.pose = self.true_pose = None
        self.pose_time = 0.0
        self.tracker = None
        self.command = (0.0, 0.0, 0.0)
        self.log = None

        self.create_subscription(PoseStamped, "robot_pose", self.on_pose, 10)
        self.create_subscription(PoseStamped, "true_pose", lambda m: setattr(self, "true_pose", pose_of(m)), 10)
        self.command_pub = self.create_publisher(Float64MultiArray, "base_commands", 10)
        self.error_pub = self.create_publisher(Float64MultiArray, "tracking_error", 10)
        self.path_pub = self.create_publisher(PathMsg, "trajectory", LATCHED)
        self.create_service(Trigger, "follow_trajectory", self.on_start)
        self.create_timer(1.0 / RATE_HZ, self.on_timer)
        self.publish_path()
        self.get_logger().info(f"Trajectory {p('trajectory')!r}: {self.path.length:.2f} m, controller {p('controller')}.")

    def on_pose(self, msg):
        with self.lock:
            self.pose, self.pose_time = pose_of(msg), time.monotonic()
        if self.get_parameter("autostart").value and self.tracker is None and self.log is None:
            self.start()

    def publish_path(self):
        msg = PathMsg()
        msg.header.frame_id = "map"
        msg.header.stamp = self.get_clock().now().to_msg()
        for (x, y), yaw in zip(self.path.xy[::5], self.path.yaw[::5]):
            pose = PoseStamped(header=msg.header)
            pose.pose.position.x, pose.pose.position.y = float(x), float(y)
            pose.pose.orientation.z, pose.pose.orientation.w = math.sin(yaw / 2), math.cos(yaw / 2)
            msg.poses.append(pose)
        self.path_pub.publish(msg)

    def start(self):
        self.tracker = Tracker(self.path, self.get_parameter("controller").value, self.params)
        self.started = time.monotonic()
        path = self.get_parameter("log_file").value
        if path:
            File(path).parent.mkdir(parents=True, exist_ok=True)
            self.log_handle = open(path, "w", newline="")
            self.log = csv.writer(self.log_handle)
            self.log.writerow(["t", "x", "y", "yaw", "true_x", "true_y", "true_yaw", "error", "true_error", "aligned"])
        else:
            self.log = False
        self.get_logger().info("Following the trajectory.")

    def on_start(self, request, response):
        if self.tracker is not None:
            response.success, response.message = False, "already following"
        elif self.pose is None:
            response.success, response.message = False, "no robot_pose yet"
        else:
            self.start()
            response.success, response.message = True, f"following {self.get_parameter('trajectory').value}"
        return response

    def send(self, command):
        p = lambda name: self.get_parameter(name).value
        self.command = limit_acceleration(self.command, command, p("max_accel"), p("max_turn_accel"), 1.0 / RATE_HZ)
        forward, left, turn = self.command
        self.command_pub.publish(Float64MultiArray(data=[float(forward), float(left), math.degrees(turn)]))

    def on_timer(self):
        if self.tracker is None:
            return
        with self.lock:
            pose, age = self.pose, time.monotonic() - self.pose_time
        if pose is None or age > self.get_parameter("pose_timeout").value:
            self.send((0.0, 0.0, 0.0))
            return
        target, e, done = self.tracker.step(pose)
        if done:
            self.send((0.0, 0.0, 0.0))
            self.command_pub.publish(Float64MultiArray(data=[0.0, 0.0, 0.0]))
            self.get_logger().info(f"Trajectory done in {time.monotonic() - self.started:.1f} s.")
            if self.log:
                self.log_handle.close()
            self.tracker = None
            return
        if self.tracker.aligned:
            target = with_min_speed(target, self.get_parameter("min_speed").value)
            heading = wrap(self.path.heading(self.tracker.index) - pose[2])
            self.error_pub.publish(Float64MultiArray(data=[float(e), float(heading)]))
        self.send(target)
        if self.log:
            true = self.true_pose
            true_e = self.path.project(true[:2], self.tracker.index)[1] if true else ""
            self.log.writerow([round(time.monotonic() - self.started, 3), *[round(v, 4) for v in pose],
                               *([round(v, 4) for v in true] if true else ["", "", ""]),
                               round(e, 4), round(true_e, 4) if true else "", int(self.tracker.aligned)])


def main():
    rclpy.init()
    node = TrajectoryFollower()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.send((0.0, 0.0, 0.0))
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
