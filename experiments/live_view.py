"""Live debug view of a real (or simulated) run: map, A* path, path following, localization and the cameras.

One window, refreshed about 5 times a second:
    left   the room map (map frame, x right, y up; 5 cm cells): room_map (fused) or occupancy_grid (overhead),
           shaded where A* may not go (robot_radius, dark red) and where it pays extra (comfort, light red);
           wall markers (blue squares, id), cubes (their colour, standoff circle), the planned A* path (blue),
           the follower's current waypoint (cyan), the driven track (green), the robot (EKF pose: yellow
           outline and heading; overhead tag pose, if any: magenta)
    right  front camera and wrist camera pictures, the mission state, the robot pose, its distance from the
           path (cross-track), the base command and the wall markers seen now
Optionally writes the window to a video (--record).

Run on the mini PC with the stack running, system python (OpenCV with a window), ROS sourced:
    python3 experiments/live_view.py --record ~/roomrunner_data/real_picks/view.mp4
Q in the window stops it.
"""
import argparse
import math
import threading
import time
from pathlib import Path

import cv2
import numpy as np
import rclpy
import yaml
from aruco_interfaces.msg import ArucoMarkerArray
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import OccupancyGrid
from nav_msgs.msg import Path as PathMsg
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from sensor_msgs.msg import Image
from std_msgs.msg import Float64MultiArray

from roomrunner_interfaces.msg import MissionStatus, ObjectPoseArray

LATCHED = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
REPO = Path(__file__).resolve().parents[1]
MARKER_MAP = REPO / "assignment_04/aruco_localization/config/classroom_map.yaml"
COLOURS = {"red": (40, 40, 230), "yellow": (0, 220, 240), "violet": (200, 60, 150), "blue": (220, 120, 0),
           "green": (60, 200, 60)}                      # BGR
SCALE = 150                                             # px per m
BOUNDS = (-0.5, -2.5, 3.5, 2.0)                         # x_min, y_min, x_max, y_max (m), as map_fusion
ROBOT_HALF = (0.17, 0.15)                               # m: half length and half width of the base outline
FRONT_EDGE = 0.105                                      # m: base centre to the front edge


def yaw_of(pose):
    q = pose.orientation
    return math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))


def image_of(msg):
    data = np.frombuffer(msg.data, np.uint8).reshape(msg.height, msg.width, -1)
    return data[:, :, ::-1].copy() if msg.encoding == "rgb8" else data.copy()


def distance_to_path(p, points):
    """Shortest distance (m) from p to the polyline, and the index of the segment it is nearest."""
    best, index = float("inf"), 0
    for i in range(len(points) - 1):
        a, b = np.array(points[i]), np.array(points[i + 1])
        ab = b - a
        t = 0.0 if not ab.any() else float(np.clip(np.dot(np.array(p) - a, ab) / np.dot(ab, ab), 0, 1))
        d = float(np.linalg.norm(np.array(p) - (a + t * ab)))
        if d < best:
            best, index = d, i
    return best, index


class Viewer(Node):
    def __init__(self, args):
        super().__init__("live_view")
        self.args, self.lock = args, threading.Lock()
        self.grid = self.pose = self.overhead = self.path = self.front = self.wrist = None
        self.objects, self.track, self.seen, self.command = {}, [], [], None
        self.state, self.detail, self.grid_name = "", "", ""
        self.create_subscription(OccupancyGrid, args.grid, self.on_grid, LATCHED)
        self.create_subscription(PoseStamped, "robot_pose", self.on_pose, 10)
        self.create_subscription(PoseStamped, "overhead_robot", self.on_overhead, 10)
        self.create_subscription(PathMsg, "planned_path", self.on_path, 10)
        self.create_subscription(ObjectPoseArray, "objects", self.on_objects, LATCHED)
        self.create_subscription(MissionStatus, "mission_status", self.on_status, 10)
        self.create_subscription(ArucoMarkerArray, "detected_markers", self.on_markers, 10)
        self.create_subscription(Float64MultiArray, "base_commands", self.on_command, 10)
        self.create_subscription(Image, "camera/image", lambda m: self.keep("front", m), 2)
        self.create_subscription(Image, "wrist_camera/image", lambda m: self.keep("wrist", m), 2)
        with open(MARKER_MAP) as f:
            self.markers = {m["id"]: m["position"][:2] for m in yaml.safe_load(f)["markers"]}

    def keep(self, name, msg):
        with self.lock:
            setattr(self, name, msg)

    def on_grid(self, msg):
        info = msg.info
        grid = np.array(msg.data, np.int8).reshape(info.height, info.width)
        with self.lock:
            self.grid = (grid, info.origin.position.x, info.origin.position.y, info.resolution)

    def on_pose(self, msg):
        with self.lock:
            self.pose = (msg.pose.position.x, msg.pose.position.y, yaw_of(msg.pose))
            if not self.track or math.dist(self.track[-1], self.pose[:2]) > 0.01:
                self.track.append(self.pose[:2])

    def on_overhead(self, msg):
        with self.lock:
            self.overhead = (msg.pose.position.x, msg.pose.position.y, yaw_of(msg.pose), time.time())

    def on_path(self, msg):
        with self.lock:
            self.path = [(p.pose.position.x, p.pose.position.y) for p in msg.poses]

    def on_objects(self, msg):
        with self.lock:
            self.objects = {o.name: (o.pose.position.x, o.pose.position.y) for o in msg.objects}

    def on_status(self, msg):
        with self.lock:
            if msg.state == "PARSE_TASK" and self.state != "PARSE_TASK":
                self.track = self.track[-1:]               # a new mission: a new track
            self.state, self.detail = msg.state, msg.detail

    def on_markers(self, msg):
        with self.lock:
            self.seen = [(m.id, math.hypot(m.pose.position.x, m.pose.position.z)) for m in msg.markers]
            self.seen_time = time.time()

    def on_command(self, msg):
        with self.lock:
            self.command = tuple(msg.data)

    # ---- drawing ------------------------------------------------------------------------------------
    def px(self, x, y):
        return int((x - BOUNDS[0]) * SCALE), int((BOUNDS[3] - y) * SCALE)

    def draw_map(self):
        w, h = int((BOUNDS[2] - BOUNDS[0]) * SCALE), int((BOUNDS[3] - BOUNDS[1]) * SCALE)
        view = np.full((h, w, 3), 90, np.uint8)                     # grey: outside the grid
        if self.grid is not None:
            grid, ox, oy, res = self.grid
            occupied = (grid >= 50).astype(np.uint8)
            free_dist = cv2.distanceTransform(1 - occupied, cv2.DIST_L2, 5) * res if occupied.any() else \
                np.full(grid.shape, 99.0, np.float32)
            cells = np.full(grid.shape + (3,), 235, np.uint8)       # free: light
            cells[grid < 0] = (150, 150, 150)                       # unknown
            cells[(free_dist < self.args.radius + self.args.comfort) & (grid >= 0)] = (190, 190, 245)
            cells[free_dist < self.args.radius] = (110, 110, 200)
            cells[occupied > 0] = (30, 30, 30)
            cells = cells[::-1]                                     # row 0 is the bottom (y = oy)
            top_left = self.px(ox, oy + grid.shape[0] * res)
            size = (int(grid.shape[1] * res * SCALE), int(grid.shape[0] * res * SCALE))
            scaled = cv2.resize(cells, size, interpolation=cv2.INTER_NEAREST)
            x0, y0 = top_left
            xa, ya, xb, yb = max(x0, 0), max(y0, 0), min(x0 + size[0], w), min(y0 + size[1], h)
            if xb > xa and yb > ya:
                view[ya:yb, xa:xb] = scaled[ya - y0:yb - y0, xa - x0:xb - x0]
        for x in np.arange(math.ceil(BOUNDS[0]), BOUNDS[2] + 0.01, 0.5):     # 0.5 m grid lines
            cv2.line(view, self.px(x, BOUNDS[1]), self.px(x, BOUNDS[3]), (120, 120, 120) if x % 1 else (60, 60, 60), 1)
        for y in np.arange(math.ceil(BOUNDS[1]), BOUNDS[3] + 0.01, 0.5):
            cv2.line(view, self.px(BOUNDS[0], y), self.px(BOUNDS[2], y), (120, 120, 120) if y % 1 else (60, 60, 60), 1)
        cv2.putText(view, "x", (w - 20, self.px(0, 0)[1] - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
        recent = {i for i, _ in self.seen} if time.time() - getattr(self, "seen_time", 0) < 1.0 else set()
        for i, (x, y) in self.markers.items():
            p = self.px(x, y)
            cv2.rectangle(view, (p[0] - 6, p[1] - 6), (p[0] + 6, p[1] + 6), (255, 120, 0), -1 if i in recent else 2)
            cv2.putText(view, f"M{i}", (p[0] + 8, p[1] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 80, 0), 2)
        for name, (x, y) in self.objects.items():
            colour = next((c for k, c in COLOURS.items() if k in name), (0, 0, 0))
            cv2.circle(view, self.px(x, y), 6, colour, -1)
            cv2.circle(view, self.px(x, y), int(self.args.standoff * SCALE), colour, 1)
            cv2.putText(view, name.split("_")[0], (self.px(x, y)[0] + 8, self.px(x, y)[1] + 16),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, colour, 2)
        if len(self.track) > 1:
            cv2.polylines(view, [np.array([self.px(*p) for p in self.track], np.int32)], False, (0, 170, 0), 2)
        if self.path:
            cv2.polylines(view, [np.array([self.px(*p) for p in self.path], np.int32)], False, (220, 90, 0), 2)
            for p in self.path:
                cv2.circle(view, self.px(*p), 3, (220, 90, 0), -1)
            goal = self.px(*self.path[-1])
            cv2.drawMarker(view, goal, (220, 0, 0), cv2.MARKER_TILTED_CROSS, 16, 2)
            if self.pose is not None:                     # the follower's next waypoint (0.15 m lookahead)
                _, i = distance_to_path(self.pose[:2], self.path)
                ahead = next((p for p in self.path[i + 1:] if math.dist(p, self.pose[:2]) > 0.15), self.path[-1])
                cv2.line(view, self.px(*self.pose[:2]), self.px(*ahead), (220, 220, 0), 1)
                cv2.circle(view, self.px(*ahead), 5, (220, 220, 0), 2)
        if self.overhead is not None and time.time() - self.overhead[3] < 15:
            self.draw_robot(view, self.overhead[:3], (200, 0, 200))
        if self.pose is not None:
            self.draw_robot(view, self.pose, (0, 200, 255))
        return view

    def draw_robot(self, view, pose, colour):
        x, y, th = pose
        c, s = math.cos(th), math.sin(th)
        corners = [(x + c * dx - s * dy, y + s * dx + c * dy) for dx, dy in
                   ((ROBOT_HALF[0], ROBOT_HALF[1]), (-ROBOT_HALF[0], ROBOT_HALF[1]),
                    (-ROBOT_HALF[0], -ROBOT_HALF[1]), (ROBOT_HALF[0], -ROBOT_HALF[1]))]
        cv2.polylines(view, [np.array([self.px(*p) for p in corners], np.int32)], True, colour, 2)
        cv2.arrowedLine(view, self.px(x, y), self.px(x + 0.3 * c, y + 0.3 * s), colour, 2, tipLength=0.3)
        cv2.circle(view, self.px(x, y), int(self.args.radius * SCALE), colour, 1)

    def draw_panel(self, height):
        panel = np.full((height, 420, 3), 25, np.uint8)
        y = 10
        for name, msg in (("front camera", self.front), ("wrist camera", self.wrist)):
            if msg is not None:
                img = cv2.resize(image_of(msg), (400, 225))
                panel[y:y + 225, 10:410] = img
            cv2.putText(panel, name, (16, y + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)
            y += 235
        lines = [f"{self.state}  {self.detail}"[:48]]
        if self.pose is not None:
            lines.append(f"EKF   x {self.pose[0]:.2f}  y {self.pose[1]:.2f}  {math.degrees(self.pose[2]):.0f} deg")
        if self.overhead is not None:
            age = time.time() - self.overhead[3]
            lines.append(f"tag   x {self.overhead[0]:.2f}  y {self.overhead[1]:.2f}  "
                         f"{math.degrees(self.overhead[2]):.0f} deg ({age:.0f} s)")
            if self.pose is not None:
                lines.append(f"EKF - tag: {100 * math.dist(self.pose[:2], self.overhead[:2]):.1f} cm")
        if self.path and self.pose is not None:
            d, _ = distance_to_path(self.pose[:2], self.path)
            lines.append(f"cross-track {100 * d:.1f} cm, to goal {math.dist(self.pose[:2], self.path[-1]):.2f} m")
        if self.command is not None:
            lines.append(f"cmd fwd {self.command[0]:.2f} left {self.command[1]:.2f} turn {self.command[2]:.0f}")
        if time.time() - getattr(self, "seen_time", 0) < 1.0 and self.seen:
            lines.append("markers " + ", ".join(f"{i} ({r:.1f} m)" for i, r in self.seen))
        if self.pose is not None:
            for name, (x, yy) in self.objects.items():
                c, s = math.cos(self.pose[2]), math.sin(self.pose[2])
                dx, dy = x - self.pose[0], yy - self.pose[1]
                ahead, left = c * dx + s * dy, -s * dx + c * dy
                if math.hypot(ahead, left) < 0.6:          # a cube near the robot: where it is in the base frame
                    lines.append(f"{name.split('_')[0]}: {100 * ahead:.0f} cm ahead "
                                 f"({100 * (ahead - FRONT_EDGE):.0f} from front), {100 * left:.0f} cm left")
        for text in lines:
            cv2.putText(panel, text, (10, y + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (230, 230, 230), 1)
            y += 24
        return panel

    def frame(self):
        with self.lock:
            view = self.draw_map()
            return np.hstack([view, self.draw_panel(view.shape[0])])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--grid", default="room_map", help="room_map (fused) or occupancy_grid (overhead)")
    parser.add_argument("--radius", type=float, default=0.22, help="A* robot_radius (m)")
    parser.add_argument("--comfort", type=float, default=0.15, help="A* comfort_distance (m)")
    parser.add_argument("--standoff", type=float, default=0.24, help="robot.yaml reach.standoff (m)")
    parser.add_argument("--record", default="", help="write the window to this .mp4")
    args = parser.parse_args()
    rclpy.init()
    node = Viewer(args)
    threading.Thread(target=rclpy.spin, args=(node,), daemon=True).start()
    writer, win = None, "RoomRunner live view (Q to close)"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    try:
        while True:
            image = node.frame()
            cv2.putText(image, time.strftime("%H:%M:%S"), (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
            if args.record:
                if writer is None:
                    Path(args.record).expanduser().parent.mkdir(parents=True, exist_ok=True)
                    writer = cv2.VideoWriter(str(Path(args.record).expanduser()), cv2.VideoWriter_fourcc(*"mp4v"),
                                             5.0, (image.shape[1], image.shape[0]))
                writer.write(image)
            cv2.imshow(win, image)
            if cv2.waitKey(200) & 0xFF == ord("q"):
                break
    except KeyboardInterrupt:
        pass
    if writer is not None:
        writer.release()
    cv2.destroyAllWindows()
    node.destroy_node()
    rclpy.try_shutdown()


if __name__ == "__main__":
    main()
