"""Room map node (EXPERIMENTAL, branch experimental/slam-map): the overhead camera's grid and the robot's own
floor rays from its front camera in one map of the whole room (map_fusion.py, floor_detection.py). Started
only with the launch option map:=fused; then the path planner plans on room_map instead of occupancy_grid.

Subscribes:
    occupancy_grid  nav_msgs/OccupancyGrid (overhead_node, latched): the overhead layer, replaced each time
    robot_pose      geometry_msgs/PoseStamped in map: where the front camera is
    camera/image    sensor_msgs/Image, the front camera (rgb8 in the simulator, bgr8 on the robot)
    camera/camera_info  its intrinsics K
Publishes:
    room_map        nav_msgs/OccupancyGrid in map (latched): 0 free, 100 occupied, -1 unknown
Service:
    save_room_map   std_srvs/Trigger: ~/roomrunner_data/maps/room_<time>.pgm/.yaml/.npz
Reads from TF:
    base -> camera (the camera's optical frame)
Parameters:
    room_bounds     [xmin, ymin, xmax, ymax] in map, m (default the simulator room: -3, -2.5, 3, 2.5)
    resolution      m per cell (0.05)
    base_height     m: height of the base frame's origin above the floor (simulator 0.049, measured in MuJoCo;
                    measure on the robot)
    max_range       m: floor rays are used up to this far (1.2 in the simulator; about 1.0 on the robot)
    ego_rate        Hz: front-camera pictures used per second (2)
    max_turn_rate   rad/s: pictures taken while turning faster are skipped (motion blur, pose lag) (0.4)
The overhead camera wins where it sees (map_fusion.RoomMap.fused). The real camera's lens distortion is not
corrected here (experimental; acceptable within about 1 m near the image centre).
"""
import math
import os
import time

import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import OccupancyGrid
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo, Image
from std_srvs.srv import Trigger
from tf2_ros import Buffer, TransformException, TransformListener

from roomrunner_perception.floor_detection import column_floor_mask, floor_rays, front_camera
from roomrunner_perception.map_fusion import RoomMap

LATCHED = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
ROBOT_RADIUS = 0.22       # m: the base (half its diagonal), where the robot stands is floor


def transform_matrix(t):
    """4 x 4 matrix of a geometry_msgs/Transform."""
    x, y, z, w = t.rotation.x, t.rotation.y, t.rotation.z, t.rotation.w
    T = np.eye(4)
    T[:3, :3] = [[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                 [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                 [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]]
    T[:3, 3] = (t.translation.x, t.translation.y, t.translation.z)
    return T


class MapFusionNode(Node):
    def __init__(self):
        super().__init__("map_fusion")
        for name, default in [("room_bounds", [-3.0, -2.5, 3.0, 2.5]), ("resolution", 0.05), ("base_height", 0.049),
                              ("max_range", 1.2), ("ego_rate", 2.0), ("max_turn_rate", 0.4), ("base_frame", "base")]:
            self.declare_parameter(name, default)
        self.room = RoomMap(self.get_parameter("room_bounds").value, self.get_parameter("resolution").value)
        self.base_height = float(self.get_parameter("base_height").value)
        self.max_range = float(self.get_parameter("max_range").value)
        self.period = 1.0 / float(self.get_parameter("ego_rate").value)
        self.max_turn_rate = float(self.get_parameter("max_turn_rate").value)
        self.base = self.get_parameter("base_frame").value
        self.K, self.pose, self.turn_rate, self.last_frame = None, None, 0.0, 0.0
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self.create_subscription(OccupancyGrid, "occupancy_grid", self.on_overhead, LATCHED)
        self.create_subscription(PoseStamped, "robot_pose", self.on_pose, 10)
        self.create_subscription(CameraInfo, "camera/camera_info", self.on_info, 2)
        self.create_subscription(Image, "camera/image", self.on_image, 2)
        self.map_pub = self.create_publisher(OccupancyGrid, "room_map", LATCHED)
        self.create_service(Trigger, "save_room_map", self.on_save)
        self.changed = False
        self.create_timer(1.0, self.publish_if_changed)
        self.get_logger().info("Room map (experimental) started: overhead grid + front-camera floor rays.")

    def on_overhead(self, msg):
        info = msg.info
        grid = np.array(msg.data, np.int8).reshape(info.height, info.width)
        self.room.set_overhead(grid, (info.origin.position.x, info.origin.position.y), info.resolution)
        self.publish()

    def on_info(self, msg):
        self.K = np.array(msg.k, float).reshape(3, 3)

    def on_pose(self, msg):
        q = msg.pose.orientation
        yaw = math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))
        now = time.monotonic()
        if self.pose is not None and now > self.pose[3]:
            turn = math.atan2(math.sin(yaw - self.pose[2]), math.cos(yaw - self.pose[2]))
            self.turn_rate = abs(turn) / (now - self.pose[3])
        self.pose = (msg.pose.position.x, msg.pose.position.y, yaw, now)

    def on_image(self, msg):
        now = time.monotonic()
        if (self.K is None or self.pose is None or now - self.last_frame < self.period or now - self.pose[3] > 0.3
                or self.turn_rate > self.max_turn_rate):
            return
        try:
            T_base_camera = transform_matrix(self.tf_buffer.lookup_transform(self.base, msg.header.frame_id,
                                                                             Time()).transform)
        except TransformException:
            return
        self.last_frame = now
        image = np.frombuffer(msg.data, np.uint8).reshape(msg.height, msg.width, -1)[:, :, :3]
        if msg.encoding.lower().startswith("bgr"):
            image = image[:, :, ::-1]
        x, y, yaw, _ = self.pose
        T_map_base = np.eye(4)
        T_map_base[:3, :3] = [[math.cos(yaw), -math.sin(yaw), 0.0], [math.sin(yaw), math.cos(yaw), 0.0], [0, 0, 1]]
        T_map_base[:3, 3] = (x, y, self.base_height)
        camera = front_camera(self.K, T_map_base @ T_base_camera)
        image = np.ascontiguousarray(image)
        start = tuple(camera.centre[:2])
        for end, hit in floor_rays(column_floor_mask(image), camera, self.max_range):
            self.room.add_ray(start, end, hit)
        self.room.clear_disc((x, y), ROBOT_RADIUS)
        self.changed = True

    def publish_if_changed(self):
        if self.changed:
            self.publish()

    def publish(self):
        grid = self.room.fused()
        msg = OccupancyGrid()
        msg.header.stamp, msg.header.frame_id = self.get_clock().now().to_msg(), "map"
        msg.info.resolution = self.room.resolution
        msg.info.height, msg.info.width = grid.shape
        msg.info.origin.position.x, msg.info.origin.position.y = self.room.origin
        msg.info.origin.orientation.w = 1.0
        msg.data = grid.ravel().tolist()
        self.map_pub.publish(msg)
        self.changed = False

    def on_save(self, request, response):
        folder = os.path.expanduser("~/roomrunner_data/maps")
        os.makedirs(folder, exist_ok=True)
        stem = os.path.join(folder, time.strftime("room_%Y%m%d_%H%M%S"))
        self.room.save(stem)
        response.success, response.message = True, stem
        self.get_logger().info(f"Room map saved: {stem}.pgm/.yaml/.npz")
        return response


def main():
    rclpy.init()
    node = MapFusionNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
