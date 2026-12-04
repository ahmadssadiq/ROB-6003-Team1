"""EKF-SLAM node (EXPERIMENTAL, branch experimental/slam-map): the robot's pose and a map of the wall markers,
built while driving from odometry and the front camera's marker detections (ekf_slam.py). It runs next to
the EKF (ekf_node.py) on the same inputs; the EKF still drives the robot unless the launch says
localization:=slam.

Subscribes:
    odom              nav_msgs/Odometry: each change is a predict step (as ekf_node)
    detected_markers  aruco_interfaces/ArucoMarkerArray in the camera frame: update steps; a new id = a new landmark
    initialpose       geometry_msgs/PoseWithCovarianceStamped in aruco_map: the seed (map_aruco_tf sends home),
                      so the SLAM map is in aruco_map. Only the first one counts once markers are mapped.
    map_markers       aruco_interfaces/ArucoMarkerArray (the measured map): NOT used by the filter, only to log
                      how far the SLAM map is from it (every 10 s)
Publishes:
    slam_pose         geometry_msgs/PoseStamped in the map frame (through T_map_aruco)
    slam_pose_cov     geometry_msgs/PoseWithCovarianceStamped in the map frame
    slam_markers      visualization_msgs/MarkerArray in map: each landmark as a disc of its 2-sigma size, its id
Parameters:
    localization_file  localization.yaml: motion_noise, max_range, update_min_motion, update_max_interval (as the EKF)
    slam_sigmas        measurement noise [s_range (fraction), s_bearing (rad), s_facing (rad/m)] (0.03, 0.02, 0.03):
                       tighter than the particle filter's, see ekf_slam.py
    transform_file     T_map_aruco.yaml
    base_frame         (default "base")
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
from visualization_msgs.msg import Marker, MarkerArray

from aruco_interfaces.msg import ArucoMarkerArray
from aruco_localization.localization_node import measurement_from_detection
from aruco_localization.transforms import matrix_from_pose_msg, matrix_from_transform_msg, matrix_to_2d
from roomrunner_localization.ekf_slam import EKFSLAM, landmark_errors
from roomrunner_localization.transform2d import matrix, transform_point, transform_pose

LATCHED = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
SEED_SIGMA = 0.02          # m and rad: how well the start pose (home) is known


class SlamNode(Node):
    def __init__(self):
        super().__init__("slam_localization")
        for name, default in [("localization_file", ""), ("transform_file", ""), ("base_frame", "base"),
                              ("slam_sigmas", [0.03, 0.02, 0.03])]:
            self.declare_parameter(name, default)
        with open(self.get_parameter("localization_file").value) as f:
            p = yaml.safe_load(f)["localization_node"]["ros__parameters"]
        self.noise = list(p["motion_noise"])
        self.sigmas = list(self.get_parameter("slam_sigmas").value)
        self.max_range = float(p.get("max_range", 5.0))
        self.min_motion = list(p.get("update_min_motion", [0.02, 0.03]))
        self.max_interval = float(p.get("update_max_interval", 1.0))
        with open(self.get_parameter("transform_file").value) as f:
            t = yaml.safe_load(f)["T_map_aruco"]
        self.T_map_aruco = matrix(t["x"], t["y"], t["yaw"])
        self.base = self.get_parameter("base_frame").value

        self.slam = None
        self.measured = {}                     # the measured marker map (only for the log)
        self.last_odom = None
        self.odom_at_update, self.time_of_update = None, 0.0
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self.create_subscription(ArucoMarkerArray, "map_markers", self.on_map, LATCHED)
        self.create_subscription(Odometry, "odom", self.on_odom, 50)
        self.create_subscription(ArucoMarkerArray, "detected_markers", self.on_detections, 10)
        self.create_subscription(PoseWithCovarianceStamped, "initialpose", self.on_initial_pose, 10)
        self.pose_pub = self.create_publisher(PoseStamped, "slam_pose", 10)
        self.cov_pub = self.create_publisher(PoseWithCovarianceStamped, "slam_pose_cov", 10)
        self.markers_pub = self.create_publisher(MarkerArray, "slam_markers", LATCHED)
        self.create_timer(1.0, self.publish_map)
        self.create_timer(10.0, self.log_map)
        self.get_logger().info(f"EKF-SLAM (experimental) started, sigmas {self.sigmas}. Waiting for initialpose.")

    def on_map(self, msg):
        for marker in msg.markers:
            T = matrix_from_pose_msg(marker.pose)
            self.measured[marker.id] = (T[0, 3], T[1, 3])

    def on_initial_pose(self, msg):
        if self.slam is not None and self.slam.slot:
            return                             # markers mapped already: a repeated home pose would erase them
        p = msg.pose.pose
        q = p.orientation
        yaw = math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))
        self.slam = EKFSLAM((p.position.x, p.position.y, yaw), np.diag([SEED_SIGMA ** 2] * 3))
        self.get_logger().info(f"SLAM starts at {p.position.x:.2f}, {p.position.y:.2f}, {math.degrees(yaw):.0f} deg.")

    def on_odom(self, msg):
        T = matrix_from_pose_msg(msg.pose.pose)
        if self.slam is not None and self.last_odom is not None:
            delta = matrix_to_2d(np.linalg.inv(self.last_odom) @ T)
            if np.any(np.abs(delta) > 1e-6):
                self.slam.predict(tuple(delta), self.noise)
        self.last_odom = T
        self.publish_pose(msg.header.stamp)

    def update_due(self):
        if self.odom_at_update is None:
            return True
        moved = matrix_to_2d(np.linalg.inv(self.odom_at_update) @ self.last_odom)
        return (math.hypot(moved[0], moved[1]) >= self.min_motion[0] or abs(moved[2]) >= self.min_motion[1]
                or time.monotonic() - self.time_of_update >= self.max_interval)

    def on_detections(self, msg):
        if self.slam is None or self.last_odom is None or not msg.markers or not self.update_due():
            return
        try:
            tf = self.tf_buffer.lookup_transform(self.base, msg.header.frame_id, Time())
        except TransformException:
            return
        T_base_camera = matrix_from_transform_msg(tf.transform)
        used = 0
        for marker in msg.markers:
            z = measurement_from_detection(T_base_camera, matrix_from_pose_msg(marker.pose))
            if z[0] > self.max_range:
                continue
            result = self.slam.update(marker.id, z, self.sigmas)
            if result == "new":
                self.get_logger().info(f"new landmark: marker {marker.id}")
            used += bool(result)
        if used:
            self.odom_at_update, self.time_of_update = self.last_odom, time.monotonic()

    def publish_pose(self, stamp):
        if self.slam is None:
            return
        x, y, yaw = transform_pose(self.T_map_aruco, self.slam.pose)
        pose = PoseStamped()
        pose.header.stamp, pose.header.frame_id = stamp, "map"
        pose.pose.position.x, pose.pose.position.y = x, y
        pose.pose.orientation.z, pose.pose.orientation.w = math.sin(yaw / 2), math.cos(yaw / 2)
        self.pose_pub.publish(pose)
        cov = PoseWithCovarianceStamped()
        cov.header, cov.pose.pose = pose.header, pose.pose
        rotate = np.eye(3)
        rotate[:2, :2] = self.T_map_aruco[:2, :2]
        P = rotate @ self.slam.P[:3, :3] @ rotate.T
        c = np.zeros((6, 6))
        for i, a in enumerate((0, 1, 5)):
            for j, b in enumerate((0, 1, 5)):
                c[a, b] = P[i, j]
        cov.pose.covariance = c.ravel().tolist()
        self.cov_pub.publish(cov)

    def publish_map(self):
        if self.slam is None:
            return
        header = PoseStamped().header
        header.stamp, header.frame_id = self.get_clock().now().to_msg(), "map"
        markers = MarkerArray(markers=[Marker(header=header, action=Marker.DELETEALL)])
        for k, (i, (mx, my, _, cov)) in enumerate(sorted(self.slam.landmarks().items())):
            x, y = transform_point(self.T_map_aruco, (mx, my))
            spread = 2 * math.sqrt(max(np.linalg.eigvalsh(cov[:2, :2]).max(), 1e-6))     # 2 sigma, m
            disc = Marker(header=header, ns="slam_landmarks", id=2 * k, type=Marker.CYLINDER, action=Marker.ADD)
            disc.pose.position.x, disc.pose.position.y, disc.pose.position.z = x, y, 0.25
            disc.pose.orientation.w = 1.0
            disc.scale.x = disc.scale.y = max(2 * spread, 0.05)
            disc.scale.z = 0.02
            disc.color.r, disc.color.g, disc.color.b, disc.color.a = 0.1, 0.4, 1.0, 0.6
            label = Marker(header=header, ns="slam_ids", id=2 * k + 1, type=Marker.TEXT_VIEW_FACING,
                           action=Marker.ADD, text=str(i))
            label.pose.position.x, label.pose.position.y, label.pose.position.z = x, y, 0.45
            label.pose.orientation.w = 1.0
            label.scale.z = 0.12
            label.color.r = label.color.g = label.color.b = label.color.a = 1.0
            markers.markers += [disc, label]
        self.markers_pub.publish(markers)

    def log_map(self):
        if self.slam is None or not self.slam.slot or not self.measured:
            return
        found = {i: v[:2] for i, v in self.slam.landmarks().items()}
        raw = landmark_errors(found, self.measured)
        if raw:
            rmse = math.sqrt(sum(e * e for e in raw.values()) / len(raw))
            self.get_logger().info(f"SLAM map: {len(found)} landmarks, {100 * rmse:.1f} cm RMSE from the measured map "
                                   f"(worst {max(raw, key=raw.get)}: {100 * max(raw.values()):.1f} cm)")


def main():
    rclpy.init()
    node = SlamNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
