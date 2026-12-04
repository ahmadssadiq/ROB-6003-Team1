"""Connects the particle filter's frame (aruco_map) to the planning map (map).

Publishes:
    TF (static)    map -> aruco_map, from T_map_aruco in the config file
    robot_pose     geometry_msgs/PoseStamped in the map frame, at `rate` Hz: TF aruco_map -> base (the particle
                   filter's correction map -> odom times the live odometry odom -> base), transformed
    initialpose    geometry_msgs/PoseWithCovarianceStamped in the aruco_map frame, twice shortly after the start:
                   the start place (initial_place), so the filter starts near the truth instead of spread over
                   the whole room (the Assignment 04 localization_node spreads its particles 0.3 m around it)
Subscribes:
    pose_estimate  geometry_msgs/PoseWithCovarianceStamped in the aruco_map frame (Assignment 04 localization_node),
                   used only while TF aruco_map -> base is not available
Parameters:
    transform_file  YAML with T_map_aruco: {x, y, yaw} (roomrunner_bringup/config/T_map_aruco.yaml)
    rate            Hz (default 20)
    places_file, initial_place   where the robot starts (places.yaml, e.g. "home"); "" = no initial pose
    source          "pf" (default): robot_pose from the particle filter (TF above). "ekf": robot_pose is the
                    EKF's estimate (ekf_pose, already in the map frame), so the EKF drives the robot.
                    "slam" (experimental): the same with slam_pose (slam_node)

Why TF and not only pose_estimate: the filter publishes pose_estimate only when it updates from a wall marker
(after 2 cm or 1 s, and only with a marker in view), so it can be silent for seconds while the robot drives.
Its TF map -> odom is published at 20 Hz and odometry carries the pose along in between.
"""
import math

import rclpy
import yaml
from geometry_msgs.msg import PoseStamped, PoseWithCovarianceStamped, TransformStamped
from rclpy.node import Node
from rclpy.time import Time
from tf2_ros import Buffer, StaticTransformBroadcaster, TransformException, TransformListener

from roomrunner_localization.transform2d import invert, matrix, transform_pose


def yaw_of(q):
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))


class MapArucoTF(Node):
    def __init__(self):
        super().__init__("map_aruco_tf")
        self.declare_parameter("transform_file", "")
        self.declare_parameter("rate", 20.0)
        self.declare_parameter("places_file", "")
        self.declare_parameter("source", "pf")
        self.declare_parameter("initial_place", "")
        with open(self.get_parameter("transform_file").value) as f:
            config = yaml.safe_load(f)
        t = config["T_map_aruco"]
        self.T_map_aruco = matrix(t["x"], t["y"], t["yaw"])
        if not config.get("measured", False):
            self.get_logger().warn("T_map_aruco is a placeholder (measured: false); measure it before trusting poses.")

        static = TransformStamped()
        static.header.stamp = self.get_clock().now().to_msg()
        static.header.frame_id, static.child_frame_id = "map", "aruco_map"
        static.transform.translation.x, static.transform.translation.y = float(t["x"]), float(t["y"])
        static.transform.rotation.z, static.transform.rotation.w = math.sin(t["yaw"] / 2), math.cos(t["yaw"] / 2)
        self.static_tf = StaticTransformBroadcaster(self)
        self.static_tf.sendTransform(static)

        self.pose_pub = self.create_publisher(PoseStamped, "robot_pose", 10)
        self.create_subscription(PoseWithCovarianceStamped, "pose_estimate", self.on_estimate, 10)
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self.tf_ok = False
        self.source = self.get_parameter("source").value
        if self.source in ("ekf", "slam"):
            self.create_subscription(PoseStamped, f"{self.source}_pose", self.pose_pub.publish, 10)
        else:
            self.create_timer(1.0 / self.get_parameter("rate").value, self.on_timer)
        self.initial = self.initial_pose()
        if self.initial is not None:
            self.initial_pub = self.create_publisher(PoseWithCovarianceStamped, "initialpose", 10)
            self.initial_sent = 0
            self.initial_timer = self.create_timer(4.0, self.send_initial_pose)
        self.get_logger().info(f"map -> aruco_map: x={t['x']} y={t['y']} yaw={t['yaw']}")

    def initial_pose(self):
        """The start place as (x, y, yaw) in aruco_map, or None."""
        name, path = self.get_parameter("initial_place").value, self.get_parameter("places_file").value
        if not name or not path:
            return None
        with open(path) as f:
            place = yaml.safe_load(f)["places"][name]
        return transform_pose(invert(self.T_map_aruco), (place["x"], place["y"], place["yaw"]))

    def send_initial_pose(self):
        """Twice, 4 s apart: the filter may not have its marker map yet the first time (it then ignores it)."""
        x, y, yaw = self.initial
        msg = PoseWithCovarianceStamped()
        msg.header.stamp, msg.header.frame_id = self.get_clock().now().to_msg(), "aruco_map"
        msg.pose.pose.position.x, msg.pose.pose.position.y = x, y
        msg.pose.pose.orientation.z, msg.pose.pose.orientation.w = math.sin(yaw / 2), math.cos(yaw / 2)
        self.initial_pub.publish(msg)
        self.initial_sent += 1
        self.get_logger().info(f"Initial pose for the filter: {x:.2f}, {y:.2f}, {math.degrees(yaw):.0f} deg")
        if self.initial_sent >= 2:
            self.initial_timer.cancel()

    def on_timer(self):
        try:
            tf = self.tf_buffer.lookup_transform("aruco_map", "base", Time())
        except TransformException:
            self.tf_ok = False
            return
        self.tf_ok = True
        t = tf.transform
        self.publish(tf.header.stamp, (t.translation.x, t.translation.y, yaw_of(t.rotation)))

    def on_estimate(self, msg):
        if self.tf_ok or self.source in ("ekf", "slam"):
            return
        p = msg.pose.pose
        self.publish(msg.header.stamp, (p.position.x, p.position.y, yaw_of(p.orientation)))

    def publish(self, stamp, pose_aruco):
        x, y, yaw = transform_pose(self.T_map_aruco, pose_aruco)
        out = PoseStamped()
        out.header.stamp, out.header.frame_id = stamp, "map"
        out.pose.position.x, out.pose.position.y = x, y
        out.pose.orientation.z, out.pose.orientation.w = math.sin(yaw / 2), math.cos(yaw / 2)
        self.pose_pub.publish(out)


def main():
    rclpy.init()
    node = MapArucoTF()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
