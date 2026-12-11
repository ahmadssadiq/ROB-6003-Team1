"""Re-seeds the EKF from the overhead camera's view of the robot-top tag, so the robot can start anywhere in the
overhead camera's view and a wrong pose (e.g. from a far wall marker) is corrected before it drives.

When a fresh overhead_robot pose arrives while the robot stands still, and the EKF's pose (robot_pose) is
further from it than `max_offset` m or `max_yaw` rad, the overhead pose is sent as initialpose (aruco_map).
The overhead camera sees the tag about every 10 s and when the mission asks for a new picture (refresh_map,
before each leg is planned), so the pose is checked right before every plan.

Without a robot tag, the overhead camera's view of the robot's body (overhead_robot_body: position only) is used
the same way for x, y when it is further than `max_body_offset` m from the EKF; the heading is kept.

Subscribes:
    overhead_robot  geometry_msgs/PoseStamped in the map frame (overhead_node, robot_tag in objects.yaml)
    overhead_robot_body  geometry_msgs/PoseStamped in the map frame: the body's centre (overhead_node)
    robot_pose      geometry_msgs/PoseStamped in the map frame (the EKF through map_aruco_tf)
    base_commands   std_msgs/Float64MultiArray: the robot counts as standing still when every command in the
                    last `still_time` s was zero (or none came)
Publishes:
    initialpose     geometry_msgs/PoseWithCovarianceStamped in the aruco_map frame
Parameters:
    transform_file  T_map_aruco.yaml          max_offset  m (0.06)       max_yaw  rad (0.10)
    still_time      s (1.0)          max_body_offset  m (0.12: the body's centre is a few cm off the base's)
"""
import math
import time

import rclpy
import yaml
from geometry_msgs.msg import PoseStamped, PoseWithCovarianceStamped
from rclpy.node import Node
from std_msgs.msg import Float64MultiArray

from roomrunner_localization.transform2d import invert, matrix, transform_pose


def yaw_of(pose):
    q = pose.orientation
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))


def wrap(angle):
    return math.atan2(math.sin(angle), math.cos(angle))


def needs_reseed(ekf, overhead, max_offset, max_yaw):
    """True when the EKF pose (x, y, yaw) is further than max_offset m or max_yaw rad from the overhead pose."""
    if ekf is None:
        return True
    return (math.hypot(ekf[0] - overhead[0], ekf[1] - overhead[1]) > max_offset
            or abs(wrap(ekf[2] - overhead[2])) > max_yaw)


class OverheadReseed(Node):
    def __init__(self):
        super().__init__("overhead_reseed")
        for name, default in (("transform_file", ""), ("max_offset", 0.06), ("max_yaw", 0.10), ("still_time", 1.0),
                              ("max_body_offset", 0.12)):
            self.declare_parameter(name, default)
        with open(self.get_parameter("transform_file").value) as f:
            t = yaml.safe_load(f)["T_map_aruco"]
        self.T_aruco_map = invert(matrix(t["x"], t["y"], t["yaw"]))
        self.ekf, self.moving_time = None, 0.0
        self.create_subscription(PoseStamped, "overhead_robot", self.on_overhead, 10)
        self.create_subscription(PoseStamped, "overhead_robot_body", self.on_body, 10)
        self.create_subscription(PoseStamped, "robot_pose", self.on_pose, 10)
        self.create_subscription(Float64MultiArray, "base_commands", self.on_command, 10)
        self.pub = self.create_publisher(PoseWithCovarianceStamped, "initialpose", 10)
        self.get_logger().info("Overhead re-seed ready: the EKF follows the robot-top tag when they disagree.")

    def on_pose(self, msg):
        self.ekf = (msg.pose.position.x, msg.pose.position.y, yaw_of(msg.pose))

    def on_command(self, msg):
        if any(abs(v) > 1e-6 for v in msg.data):
            self.moving_time = time.monotonic()

    def on_body(self, msg):
        if self.ekf is None or time.monotonic() - self.moving_time < self.get_parameter("still_time").value:
            self.last_body = None
            return
        body = (msg.pose.position.x, msg.pose.position.y, self.ekf[2])
        previous, self.last_body = getattr(self, "last_body", None), body
        if previous is None or math.hypot(body[0] - previous[0], body[1] - previous[1]) > 0.06:
            return                       # two pictures in a row must agree before the EKF is moved
        if math.hypot(body[0] - self.ekf[0], body[1] - self.ekf[1]) > self.get_parameter("max_body_offset").value:
            self.send(body, "the overhead camera's view of the robot's body (heading kept)")

    def on_overhead(self, msg):
        if time.monotonic() - self.moving_time < self.get_parameter("still_time").value:
            return                                   # the picture may be older than the robot's motion
        overhead = (msg.pose.position.x, msg.pose.position.y, yaw_of(msg.pose))
        if not needs_reseed(self.ekf, overhead, self.get_parameter("max_offset").value,
                            self.get_parameter("max_yaw").value):
            return
        self.send(overhead, "the overhead tag")

    def send(self, overhead, source):
        x, y, yaw = transform_pose(self.T_aruco_map, overhead)
        out = PoseWithCovarianceStamped()
        out.header.stamp, out.header.frame_id = self.get_clock().now().to_msg(), "aruco_map"
        out.pose.pose.position.x, out.pose.pose.position.y = float(x), float(y)
        out.pose.pose.orientation.z, out.pose.pose.orientation.w = math.sin(yaw / 2), math.cos(yaw / 2)
        cov = [0.0] * 36
        cov[0] = cov[7] = 0.03 ** 2
        cov[35] = math.radians(3) ** 2
        out.pose.covariance = cov
        self.pub.publish(out)
        before = "none" if self.ekf is None else (f"({self.ekf[0]:.2f}, {self.ekf[1]:.2f}, "
                                                  f"{math.degrees(self.ekf[2]):.0f} deg)")
        self.ekf = overhead                          # until the next robot_pose: no second re-seed from this one
        self.get_logger().info(f"EKF re-seeded from {source}: {before} -> ({overhead[0]:.2f}, "
                               f"{overhead[1]:.2f}, {math.degrees(overhead[2]):.0f} deg) in map")


def main():
    rclpy.init()
    node = OverheadReseed()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    rclpy.try_shutdown()


if __name__ == "__main__":
    main()
