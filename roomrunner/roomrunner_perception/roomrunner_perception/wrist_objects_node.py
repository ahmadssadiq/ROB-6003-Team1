"""Publishes the cuboids the wrist camera sees, in the base frame (wrist_align.py), for the final alignment
before a pick. Only meaningful while the arm is folded in the travel pose (the calibrated view).

Subscribes:
    wrist_camera/image  sensor_msgs/Image (bgr8)
    camera/image        sensor_msgs/Image (bgr8), the front camera on the base
Publishes:
    wrist_objects       roomrunner_interfaces/ObjectPoseArray, frame "base", at most `rate` Hz (needs the homography)
    wrist_blobs         roomrunner_interfaces/ObjectPoseArray, frame "wrist_camera": each cuboid's blob in the
                        picture, position.x, y = pixel column and row, position.z = area (px); no calibration needed
    front_blobs         the same for the front camera (frame "camera"): used to turn the base to face a cuboid
    front_objects       roomrunner_interfaces/ObjectPoseArray, frame "base": each cuboid's centre on the floor from
                        the front camera (its bottom edge, wrist_align.cube_ahead); kind "too_close" when its
                        bottom edge is cut off by the picture (nearer than the camera sees, x is an upper bound)
Parameters:
    settings_file       wrist_align.yaml (homography, colours, min_area)       rate  Hz (5)
    intrinsics_file     the front camera's calibration (Assignment 04 camera_intrinsics.yaml)
    camera_x, camera_height, camera_pitch   the front lens: m ahead of the base centre, m above the floor, rad
                        tilted up (robot.yaml camera_link)
    floor_row           front picture rows above this are ignored (230: just below the horizon, ~row 207 for
                        the 9.6 deg tilt): cuboids are on the floor, red marks on the wall are not
"""
import time

import numpy as np
import rclpy
import yaml
from rclpy.node import Node
from sensor_msgs.msg import Image

from roomrunner_interfaces.msg import ObjectPose, ObjectPoseArray
from roomrunner_perception.wrist_align import cube_ahead, find_blob, find_blob_box, to_base


class WristObjects(Node):
    def __init__(self):
        super().__init__("wrist_objects")
        self.declare_parameter("settings_file", "")
        self.declare_parameter("rate", 5.0)
        for name, default in (("intrinsics_file", ""), ("camera_x", 0.132), ("camera_height", 0.043),
                              ("camera_pitch", 0.1676), ("floor_row", 230)):
            self.declare_parameter(name, default)
        self.K = self.dist = None
        if self.get_parameter("intrinsics_file").value:
            with open(self.get_parameter("intrinsics_file").value) as f:
                cal = yaml.safe_load(f)
            self.K = np.array(cal["camera_matrix"]["data"], float).reshape(3, 3)
            self.dist = np.array(cal["distortion_coefficients"]["data"], float)
        with open(self.get_parameter("settings_file").value) as f:
            self.cfg = yaml.safe_load(f)
        self.last = 0.0
        self.pub = self.create_publisher(ObjectPoseArray, "wrist_objects", 10)
        self.blob_pub = self.create_publisher(ObjectPoseArray, "wrist_blobs", 10)
        if self.cfg.get("homography") is None:
            self.get_logger().warn("wrist_align.yaml has no homography (calibrate_wrist.py): only wrist_blobs.")
        self.create_subscription(Image, "wrist_camera/image", self.on_image, 2)
        self.front_pub = self.create_publisher(ObjectPoseArray, "front_blobs", 10)
        self.front_objects_pub = self.create_publisher(ObjectPoseArray, "front_objects", 10)
        self.front_last = 0.0
        self.create_subscription(Image, "camera/image", self.on_front, 2)
        self.get_logger().info("Wrist objects ready.")

    def blobs(self, image, frame, stamp):
        out = ObjectPoseArray()
        out.header.stamp, out.header.frame_id = stamp, frame
        for name, (low, high) in self.cfg["colours"].items():
            blob = find_blob(image, low, high, self.cfg.get("min_area", 300))
            if blob is not None:
                seen = ObjectPose(name=name, kind="cuboid", tag_id=-1, confidence=1.0)
                seen.pose.position.x, seen.pose.position.y, seen.pose.position.z = blob[0], blob[1], float(blob[2])
                seen.pose.orientation.w = 1.0
                out.objects.append(seen)
        return out

    def on_front(self, msg):
        if time.monotonic() - self.front_last < 1.0 / self.get_parameter("rate").value:
            return
        self.front_last = time.monotonic()
        image = np.frombuffer(msg.data, np.uint8).reshape(msg.height, msg.width, -1)
        image = image[:, :, ::-1].copy() if msg.encoding == "rgb8" else image.copy()
        image[:self.get_parameter("floor_row").value] = 0   # above the floor's horizon: wall, whiteboard (red marks)
        self.front_pub.publish(self.blobs(image, "camera", msg.header.stamp))
        if self.K is None:
            return
        out = ObjectPoseArray()
        out.header.stamp, out.header.frame_id = msg.header.stamp, "base"
        for name, (low, high) in self.cfg["colours"].items():
            box = find_blob_box(image, low, high, self.cfg.get("min_area", 300))
            found = None if box is None else cube_ahead(
                box, image.shape[0], self.K, self.dist, self.get_parameter("camera_x").value,
                self.get_parameter("camera_height").value, self.get_parameter("camera_pitch").value)
            if found is None:
                continue
            obj = ObjectPose(name=name, kind="too_close" if found[2] else "cuboid", tag_id=-1, confidence=1.0)
            obj.pose.position.x, obj.pose.position.y = found[0], found[1]
            obj.pose.orientation.w = 1.0
            out.objects.append(obj)
        self.front_objects_pub.publish(out)

    def on_image(self, msg):
        if time.monotonic() - self.last < 1.0 / self.get_parameter("rate").value:
            return
        self.last = time.monotonic()
        image = np.frombuffer(msg.data, np.uint8).reshape(msg.height, msg.width, -1)
        if msg.encoding == "rgb8":
            image = image[:, :, ::-1].copy()
        out, blobs = ObjectPoseArray(), ObjectPoseArray()
        out.header.stamp, out.header.frame_id = msg.header.stamp, "base"
        blobs.header.stamp, blobs.header.frame_id = msg.header.stamp, "wrist_camera"
        for name, (low, high) in self.cfg["colours"].items():
            blob = find_blob(image, low, high, self.cfg.get("min_area", 300))
            if blob is None:
                continue
            seen = ObjectPose(name=name, kind="cuboid", tag_id=-1, confidence=1.0)
            seen.pose.position.x, seen.pose.position.y, seen.pose.position.z = blob[0], blob[1], float(blob[2])
            seen.pose.orientation.w = 1.0
            blobs.objects.append(seen)
            if self.cfg.get("homography") is None:
                continue
            x, y = to_base(self.cfg["homography"], blob[0], blob[1])
            obj = ObjectPose(name=name, kind="cuboid", tag_id=-1, confidence=1.0)
            obj.pose.position.x, obj.pose.position.y = x, y
            obj.pose.orientation.w = 1.0
            out.objects.append(obj)
        self.blob_pub.publish(blobs)
        if self.cfg.get("homography") is not None:
            self.pub.publish(out)


def main():
    rclpy.init()
    node = WristObjects()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    rclpy.try_shutdown()


if __name__ == "__main__":
    main()
