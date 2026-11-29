"""EKF localization node: the robot's pose from odometry and the wall markers (ekf.py), next to the Assignment 04
particle filter, on the same inputs and with the same noise settings, so E1 can compare them.

Subscribes:
    odom              nav_msgs/Odometry: each change is a predict step (as in localization_node)
    detected_markers  aruco_interfaces/ArucoMarkerArray in the camera frame (aruco_detector): update steps
    map_markers       aruco_interfaces/ArucoMarkerArray in the aruco_map frame (aruco_map_publisher)
    initialpose       geometry_msgs/PoseWithCovarianceStamped in aruco_map: start here (map_aruco_tf sends home)
Publishes:
    ekf_pose          geometry_msgs/PoseStamped in the map frame (through T_map_aruco), at every odometry step
    ekf_pose_cov      geometry_msgs/PoseWithCovarianceStamped in the map frame
Reads from TF:
    base -> camera
Parameters:
    localization_file  the particle filter's localization.yaml: motion_noise, measurement_sigmas, max_range,
                       update_min_motion, update_max_interval are used as they are (a fair comparison)
    transform_file     T_map_aruco.yaml
    base_frame         (default "base")

Without an initial pose it starts from its first marker detection (one marker gives position and heading).
Like the particle filter it updates only after the robot moved 2 cm / turned, or after 1 s: pictures of a
robot standing still are not independent measurements.
"""
import math
import time

import numpy as np
import rclpy
import yaml
from geometry_msgs.msg import PoseStamped, PoseWithCovarianceStamped
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from rclpy.time import Time
from tf2_ros import Buffer, TransformException, TransformListener

from aruco_interfaces.msg import ArucoMarkerArray
from aruco_localization.localization_node import measurement_from_detection
from aruco_localization.transforms import matrix_from_pose_msg, matrix_from_transform_msg, matrix_to_2d
from roomrunner_localization.ekf import EKF
from roomrunner_localization.transform2d import invert, matrix, transform_pose

LATCHED = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)


class EKFNode(Node):
    def __init__(self):
        super().__init__("ekf_localization")
        for name, default in [("localization_file", ""), ("transform_file", ""), ("base_frame", "base")]:
            self.declare_parameter(name, default)
        with open(self.get_parameter("localization_file").value) as f:
            p = yaml.safe_load(f)["localization_node"]["ros__parameters"]
        self.noise, self.sigmas = list(p["motion_noise"]), list(p["measurement_sigmas"])
        self.max_range = float(p.get("max_range", 5.0))
        self.min_motion = list(p.get("update_min_motion", [0.02, 0.03]))
        self.max_interval = float(p.get("update_max_interval", 1.0))
        with open(self.get_parameter("transform_file").value) as f:
            t = yaml.safe_load(f)["T_map_aruco"]
        self.T_map_aruco = matrix(t["x"], t["y"], t["yaw"])
        self.base = self.get_parameter("base_frame").value

        self.ekf = None
        self.markers = {}                      # id -> (x, y, facing) in aruco_map
        self.last_odom = None                  # 4x4 odom pose at the last predict step
        self.odom_at_update, self.time_of_update = None, 0.0
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self.create_subscription(ArucoMarkerArray, "map_markers", self.on_map, LATCHED)
        self.create_subscription(Odometry, "odom", self.on_odom, 50)
        self.create_subscription(ArucoMarkerArray, "detected_markers", self.on_detections, 10)
        self.create_subscription(PoseWithCovarianceStamped, "initialpose", self.on_initial_pose, 10)
        self.pose_pub = self.create_publisher(PoseStamped, "ekf_pose", 10)
        self.cov_pub = self.create_publisher(PoseWithCovarianceStamped, "ekf_pose_cov", 10)
        self.get_logger().info("EKF localization started. Waiting for map_markers.")

    def on_map(self, msg):
        for marker in msg.markers:
            T = matrix_from_pose_msg(marker.pose)
            self.markers[marker.id] = (T[0, 3], T[1, 3], math.atan2(T[1, 2], T[0, 2]))

    def on_initial_pose(self, msg):
        p = msg.pose.pose
        q = p.orientation
        yaw = math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))
        self.ekf = EKF((p.position.x, p.position.y, yaw), np.diag([0.1 ** 2, 0.1 ** 2, 0.1 ** 2]))
        self.get_logger().info(f"EKF starts at {p.position.x:.2f}, {p.position.y:.2f}, {math.degrees(yaw):.0f} deg.")

    def on_odom(self, msg):
        T = matrix_from_pose_msg(msg.pose.pose)
        if self.ekf is not None and self.last_odom is not None:
            delta = matrix_to_2d(np.linalg.inv(self.last_odom) @ T)
            if np.any(np.abs(delta) > 1e-6):
                self.ekf.predict(tuple(delta), self.noise)
        self.last_odom = T
        self.publish(msg.header.stamp)

    def update_due(self):
        if self.odom_at_update is None:
            return True
        moved = matrix_to_2d(np.linalg.inv(self.odom_at_update) @ self.last_odom)
        return (math.hypot(moved[0], moved[1]) >= self.min_motion[0] or abs(moved[2]) >= self.min_motion[1]
                or time.monotonic() - self.time_of_update >= self.max_interval)

    def on_detections(self, msg):
        if not self.markers or self.last_odom is None or not msg.markers:
            return
        if self.ekf is not None and not self.update_due():
            return
        try:
            tf = self.tf_buffer.lookup_transform(self.base, msg.header.frame_id, Time())
        except TransformException:
            return
        T_base_camera = matrix_from_transform_msg(tf.transform)
        used = 0
        for marker in msg.markers:
            if marker.id not in self.markers:
                continue
            z = measurement_from_detection(T_base_camera, matrix_from_pose_msg(marker.pose))
            if z[0] > self.max_range:
                continue
            if self.ekf is None:
                self.ekf = EKF.from_marker(self.markers[marker.id], z, self.sigmas)
                self.get_logger().info(f"EKF started from marker {marker.id}.")
                continue
            used += self.ekf.update(self.markers[marker.id], z, self.sigmas)
        if used:
            self.odom_at_update, self.time_of_update = self.last_odom, time.monotonic()

    def publish(self, stamp):
        if self.ekf is None:
            return
        x, y, yaw = transform_pose(self.T_map_aruco, self.ekf.pose)
        pose = PoseStamped()
        pose.header.stamp, pose.header.frame_id = stamp, "map"
        pose.pose.position.x, pose.pose.position.y = x, y
        pose.pose.orientation.z, pose.pose.orientation.w = math.sin(yaw / 2), math.cos(yaw / 2)
        self.pose_pub.publish(pose)
        cov = PoseWithCovarianceStamped()
        cov.header, cov.pose.pose = pose.header, pose.pose
        rotate = np.eye(3)                         # P is in aruco_map: turn x, y into the map frame
        rotate[:2, :2] = self.T_map_aruco[:2, :2]
        P = rotate @ self.ekf.P @ rotate.T
        c = np.zeros((6, 6))
        for i, a in enumerate((0, 1, 5)):
            for j, b in enumerate((0, 1, 5)):
                c[a, b] = P[i, j]
        cov.pose.covariance = c.ravel().tolist()
        self.cov_pub.publish(cov)


def main():
    rclpy.init()
    node = EKFNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
