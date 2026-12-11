"""Overhead camera node (runs on Mourya's laptop): one frame every capture_period seconds, or on request.

Publishes (latched):
    occupancy_grid  nav_msgs/OccupancyGrid in the map frame (0 free, 100 occupied, -1 not seen)
    obstacles       visualization_msgs/MarkerArray in the map frame: each obstacle as a box (RViz), its centre as text
    objects         roomrunner_interfaces/ObjectPoseArray in the map frame: tagged objects (tray) and the
                    colour cuboids (tag_id -1)
    overhead_robot  geometry_msgs/PoseStamped in the map frame: the robot-top tag, only if the robot has one
    overhead_robot_body  geometry_msgs/PoseStamped in the map frame: the centre of the robot's body in the picture
                    (position only; robot_search_radius in objects.yaml), for overhead_reseed
                    (objects.yaml robot_tag; our robot has none and localizes from the wall markers)
Subscribes:
    robot_pose      geometry_msgs/PoseStamped in the map frame (the robot's own wall-marker localization):
                    the robot is not in the empty-floor picture, so its footprint is cleared from the grid
                    there (only a pose less than 2 s old). Without a robot tag, nothing is published until
                    there is one.
Service:
    refresh_map     std_srvs/Trigger: take a frame now (the mission FSM calls it before planning and after
                    each pick or place)
Parameters:
    camera_file     overhead_camera.yaml (calibration, grid)      objects_file   objects.yaml (tag table)
    network_delay, network_jitter   simulator only (default 0): this node runs on Mourya's laptop, so on the real
                    system every message to and from the robot PC crosses the network. In the simulator everything
                    runs on one PC; these add that delay (s, +- jitter s, uniform) to the refresh_map request, the
                    published results, the reply, and the robot_pose this node uses to clear the robot.
    image_topic     "" (default): the USB camera of camera_file. Otherwise a sensor_msgs/Image topic to take
                    the pictures from instead (the simulator's overhead camera, roomrunner_sim)

The camera is opened only for each capture, so it is free in between and the laptop does little work.
The image processing itself is overhead_pipeline.process_frame (plain Python, tested on synthetic pictures).
"""
import random
import threading
import time
from collections import deque

import cv2
import numpy as np
import rclpy
import yaml
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import OccupancyGrid
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from sensor_msgs.msg import Image
from visualization_msgs.msg import Marker, MarkerArray
from rclpy.qos import DurabilityPolicy, QoSProfile
from std_srvs.srv import Trigger

from roomrunner_interfaces.msg import ObjectPose, ObjectPoseArray
from roomrunner_perception.frame_source import read_frame
from roomrunner_perception.overhead_camera import camera_from_config, load_intrinsics
from roomrunner_perception.overhead_pipeline import make_detector, process_frame, yaw_to_quaternion_zw

LATCHED = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)


class OverheadNode(Node):
    def __init__(self):
        super().__init__("overhead_node")
        self.declare_parameter("camera_file", "")
        self.declare_parameter("objects_file", "")
        self.declare_parameter("image_topic", "")
        self.declare_parameter("network_delay", 0.0)
        self.declare_parameter("network_jitter", 0.0)
        with open(self.get_parameter("camera_file").value) as f:
            self.cfg = yaml.safe_load(f)
        with open(self.get_parameter("objects_file").value) as f:
            self.objects_cfg = yaml.safe_load(f)
        if not self.cfg.get("calibrated") or not self.cfg.get("homography"):
            raise RuntimeError("The overhead camera is not calibrated yet: run calibrate_overhead first.")
        self.K, self.dist = load_intrinsics(self.cfg.get("intrinsics_file", ""))
        self.camera = camera_from_config(self.cfg, self.K)
        if not self.camera.has_pose:
            self.get_logger().warn("No intrinsics/camera pose: tag heights are ignored, so raised tags (robot, "
                                   "blocks) are placed too far from the centre of the image, and a tall block "
                                   "(the 3 cm cube) far from the centre is not found.")
        self.empty = None
        self.load_empty_floor()
        self.detector = make_detector(self.cfg.get("dictionary", "DICT_4X4_50"))

        self.image_topic = self.get_parameter("image_topic").value
        self.image, self.image_time, self.image_lock = None, 0.0, threading.Lock()
        group = ReentrantCallbackGroup()
        if self.image_topic:
            self.create_subscription(Image, self.image_topic, self.on_image, 2, callback_group=group)

        self.grid_pub = self.create_publisher(OccupancyGrid, "occupancy_grid", LATCHED)
        self.objects_pub = self.create_publisher(ObjectPoseArray, "objects", LATCHED)
        self.obstacles_pub = self.create_publisher(MarkerArray, "obstacles", LATCHED)
        self.robot_pub = self.create_publisher(PoseStamped, "overhead_robot", 10)
        self.body_pub = self.create_publisher(PoseStamped, "overhead_robot_body", 10)
        self.robot_pose, self.robot_pose_time = None, 0.0
        self.pose_queue = deque(maxlen=200)          # (arrival time, pose): /robot_pose after the network delay
        self.create_subscription(PoseStamped, "robot_pose", self.on_robot_pose, 10, callback_group=group)
        self.create_service(Trigger, "refresh_map", self.on_refresh, callback_group=group)
        self.create_timer(float(self.cfg.get("capture_period", 10.0)), self.on_timer, callback_group=group)
        if not self.image_topic:
            self.on_timer()          # first picture now; if the camera (e.g. a phone) is not answering yet, retry on the timer

    def load_empty_floor(self):
        """The empty-floor picture, once it exists (the simulator writes its own a moment after it starts)."""
        path = self.cfg.get("empty_floor_image")
        if path and self.empty is None:
            self.empty = cv2.imread(path)
            if self.empty is None:
                self.get_logger().warn(f"No empty-floor picture at {path} yet: no obstacles until there is one.",
                                       throttle_duration_sec=30.0)

    def network_time(self):
        """One network trip in the simulator (0 on the real system, where the network delays it by itself)."""
        delay, jitter = self.get_parameter("network_delay").value, self.get_parameter("network_jitter").value
        return max(0.0, delay + random.uniform(-jitter, jitter)) if delay > 0 else 0.0

    def transit(self):
        trip = self.network_time()
        if trip:
            time.sleep(trip)

    def on_robot_pose(self, msg):
        q = msg.pose.orientation
        yaw = np.arctan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))
        self.pose_queue.append((time.monotonic() + self.network_time(), (msg.pose.position.x, msg.pose.position.y, float(yaw))))

    def arrived_robot_pose(self):
        """The newest /robot_pose that has reached this node (after the simulated network delay)."""
        now = time.monotonic()
        arrived = [(t, pose) for t, pose in list(self.pose_queue) if t <= now]
        if arrived:
            self.robot_pose_time, self.robot_pose = arrived[-1]
        return self.robot_pose if now - self.robot_pose_time < 2.0 else None

    def on_image(self, msg):
        frame = np.frombuffer(msg.data, np.uint8).reshape(msg.height, msg.width, 3)
        if msg.encoding == "rgb8":
            frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
        with self.image_lock:
            self.image, self.image_time = frame, time.monotonic()

    def on_timer(self):
        try:
            self.capture()
        except RuntimeError as error:
            self.get_logger().warn(str(error), throttle_duration_sec=10.0)

    def grab(self):
        if self.image_topic:          # a picture taken after this request (the room may just have changed)
            asked = time.monotonic()
            while time.monotonic() - asked < 5.0:
                with self.image_lock:
                    if self.image_time > asked:
                        return self.image
                time.sleep(0.05)
            raise RuntimeError(f"no picture on {self.image_topic}")
        frame = read_frame(self.cfg["device"], self.cfg["width"], self.cfg["height"])   # USB camera or phone URL
        if frame is None:
            raise RuntimeError(f"no frame from the overhead camera ({self.cfg['device']})")
        return cv2.undistort(frame, self.K, self.dist) if self.K is not None else frame

    def on_refresh(self, request, response):
        self.transit()                               # the request from the robot PC reaches this laptop
        try:
            response.message = self.capture()
            response.success = True
        except RuntimeError as error:
            response.success, response.message = False, str(error)
        self.transit()                               # the reply goes back
        return response

    def capture(self):
        self.load_empty_floor()
        frame = self.grab()
        robot = self.arrived_robot_pose()
        if robot is None and self.objects_cfg.get("robot_tag") is None:
            # Without a tag on the robot, its own pose is the only way to tell the robot from obstacles and
            # objects in the picture: wait for the robot's localization instead of publishing a wrong map.
            raise RuntimeError("waiting for robot_pose (the robot has no tag; it localizes from the wall markers)")
        result = process_frame(frame, self.camera, self.detector, self.objects_cfg, self.cfg["grid"], self.empty,
                               robot)
        stamp = self.get_clock().now().to_msg()
        self.transit()                               # the results travel to the robot PC

        objects = ObjectPoseArray()
        objects.header.stamp, objects.header.frame_id = stamp, "map"
        for o in result["objects"]:
            obj = ObjectPose(name=o["name"], kind=o["kind"], tag_id=o["tag_id"], confidence=float(o["confidence"]))
            obj.pose.position.x, obj.pose.position.y = o["x"], o["y"]
            obj.pose.orientation.z, obj.pose.orientation.w = yaw_to_quaternion_zw(o["yaw"])
            objects.objects.append(obj)
        self.objects_pub.publish(objects)

        if result["robot"] is not None:
            x, y, yaw = result["robot"]
            robot = PoseStamped()
            robot.header = objects.header
            robot.pose.position.x, robot.pose.position.y = x, y
            robot.pose.orientation.z, robot.pose.orientation.w = yaw_to_quaternion_zw(yaw)
            self.robot_pub.publish(robot)

        g, grid = self.cfg["grid"], result["grid"]
        msg = OccupancyGrid()
        msg.header.stamp, msg.header.frame_id = stamp, "map"
        msg.info.resolution = float(g["resolution"])
        msg.info.height, msg.info.width = grid.shape
        msg.info.origin.position.x, msg.info.origin.position.y = map(float, g["origin"])
        msg.info.origin.orientation.w = 1.0
        msg.data = grid.ravel().tolist()
        self.grid_pub.publish(msg)
        self.obstacles_pub.publish(obstacle_markers(result["obstacles"], objects.header))
        summary = f"{len(objects.objects)} objects: {[o.name for o in objects.objects]}"
        if result["obstacles"]:
            summary += "; obstacles (map x, y, size m): " + ", ".join(
                f"({b['x']:.2f}, {b['y']:.2f}, {b['size_x']:.2f} x {b['size_y']:.2f})" for b in result["obstacles"])
        if result.get("robot_seen") is not None:
            summary += "; robot body seen at ({:.2f}, {:.2f})".format(*result["robot_seen"])
            body = PoseStamped()
            body.header = objects.header
            body.pose.position.x, body.pose.position.y = result["robot_seen"]
            body.pose.orientation.w = 1.0
            self.body_pub.publish(body)
        self.get_logger().info(summary)
        return summary


def obstacle_markers(obstacles, header, height=0.15):
    """The obstacle boxes as RViz markers in the map frame: a red box each, with its centre in metres."""
    markers = MarkerArray(markers=[Marker(header=header, action=Marker.DELETEALL)])
    for i, b in enumerate(obstacles):
        box = Marker(header=header, ns="obstacles", id=2 * i, type=Marker.CUBE, action=Marker.ADD)
        box.pose.position.x, box.pose.position.y, box.pose.position.z = b["x"], b["y"], height / 2
        box.pose.orientation.w = 1.0
        box.scale.x, box.scale.y, box.scale.z = b["size_x"], b["size_y"], height
        box.color.r, box.color.g, box.color.b, box.color.a = 0.9, 0.1, 0.1, 0.6
        label = Marker(header=header, ns="obstacle_labels", id=2 * i + 1, type=Marker.TEXT_VIEW_FACING,
                       action=Marker.ADD, text=f"({b['x']:.2f}, {b['y']:.2f})")
        label.pose.position.x, label.pose.position.y, label.pose.position.z = b["x"], b["y"], height + 0.1
        label.pose.orientation.w = 1.0
        label.scale.z = 0.08
        label.color.r = label.color.g = label.color.b = label.color.a = 1.0
        markers.markers += [box, label]
    return markers


def main():
    rclpy.init()
    node = OverheadNode()
    executor = MultiThreadedExecutor()
    executor.add_node(node)
    try:
        executor.spin()
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
