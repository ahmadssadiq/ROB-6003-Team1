"""Mission state machine node: runs each TaskSpec with the navigation and pick/place skills.

The states and transitions are in fsm.py and the mission logic in mission.py (both tested without ROS);
this node only connects them to ROS.

Subscribes:
    task_spec       roomrunner_interfaces/TaskSpec
    objects         roomrunner_interfaces/ObjectPoseArray (map frame); an object hidden by the robot next to it is
                    kept at its last position (object_memory)
    robot_pose      geometry_msgs/PoseStamped (map frame)
Publishes:
    mission_status  roomrunner_interfaces/MissionStatus, on every state change and once a second
    planned_path    nav_msgs/Path (map frame), the path of the current leg
Uses:
    refresh_map     std_srvs/Trigger (overhead camera; skipped if it is not running, as in stub mode)
    plan_path       roomrunner_interfaces/PlanPath (service)
    navigate_to     roomrunner_interfaces/NavigateTo (action)
    pick_place      roomrunner_interfaces/PickPlace (action)
Parameters:
    places_file         YAML with a "places" section of named poses, such as home
    standoff            m between the base centre and an object when the base stops next to it (0.24: robot.yaml
                        reach.standoff, inside the scripted pick's reach and in the middle of where ACT was trained)
    position_tolerance  m (0.03)        yaw_tolerance  rad (0.05)
    max_retries         retries per mission after a failed leg (2)
    pose_timeout        s without robot_pose during navigation before localization counts as lost (2.0)
    blocked_map         EXPERIMENTAL (map:=fused): an OccupancyGrid topic (room_map) to check the path ahead
                        while driving; a new obstacle on it stops the drive and plans again (path_check.py).
                        Default "": no check, as before
    wrist_align         true: after stopping next to an object, the wrist camera (arm folded) measures where the
                        object is relative to the base (wrist_objects, wrist_align.yaml) and the base is moved
                        so it is `standoff` ahead and centred; the pick gets that base-frame position. Corrects
                        the localization error (10-15 cm with wall markers only) that ACT cannot (default false)
    align_tolerance     m: good enough when the object is this close to (standoff, 0) (0.015)
    align_turn          true: after stopping next to an object, turn the base slowly on the spot until the object
                        is in the middle of the front camera's picture (front_blobs, wrist_objects node), then
                        pick; corrects the heading part of the localization error (default false)
    turn_speed          deg/s while searching (8)           center_tolerance  px from the picture's middle (20)
    search_angle        deg: the turn searches this far in one direction (360: a full turn) before giving up
    approach_x          m: after the turn, the base creeps straight forward/back until the front camera puts the
                        object's centre this far ahead of the base centre (0.255: the middle of ACT's trained
                        x 0.17-0.30 that the front camera can still measure; front_objects), within
                        approach_tolerance m (0.012). It never moves while it cannot see the object, and at most
                        0.4 m. creep_speed m/s (0.03)
    max_cube_distance   m: the turn only stops for the object when the front camera puts it nearer than this (0.6);
                        a red mark far away is not the cube next to the robot
    max_creep           m: the creep moves at most this far (0.15); a bigger error means the pose is wrong
    held_min_area       px: with align_turn, a pick counts only if the wrist camera then sees the object at least
                        this big (between the jaws); the gripper reading alone was fooled once (4000)
    wrist_target        (unused now) [column, row] px where the object should sit in the wrist camera's picture (arm folded)
                        for ACT: about reach.standoff ahead ([412, 150]: row 150 = about 0.245 m; in the 279
                        training episodes the cube shows at rows 14-197 (0.30-0.23 m) and hides under the jaws
                        nearer); after the turn the
                        base creeps forward/back (and turns a little) until it is there within wrist_tolerance px
    pick_tries          a failed pick is tried again where the base stands, this many times in all, before the
                        leg is re-planned (3; 1 = as before)
"""
import math
import threading
import time

import rclpy
import yaml
import numpy as np
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import OccupancyGrid, Path
from rclpy.action import ActionClient
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from std_msgs.msg import Float64MultiArray, String
from std_srvs.srv import Trigger

from roomrunner_interfaces.action import NavigateTo, PickPlace
from roomrunner_interfaces.msg import MissionStatus, ObjectPoseArray, TaskSpec
from roomrunner_interfaces.srv import PlanPath
from roomrunner_planning.fsm import MissionStateMachine
from roomrunner_planning.mission import needs_final_approach, run_mission
from roomrunner_planning.object_memory import remember
from roomrunner_planning.path_check import path_blocked
from roomrunner_planning.validator import validate


class Timeout(Exception):
    pass


def yaw_of(pose):
    q = pose.orientation
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))


def pose_stamped(x, y, yaw):
    pose = PoseStamped()
    pose.header.frame_id = "map"
    pose.pose.position.x, pose.pose.position.y = float(x), float(y)
    pose.pose.orientation.z, pose.pose.orientation.w = math.sin(yaw / 2), math.cos(yaw / 2)
    return pose


def approach_pose(robot_xy, target_xy, standoff):
    """Where the base stops next to a target: `standoff` metres short of it, facing it."""
    dx, dy = target_xy[0] - robot_xy[0], target_xy[1] - robot_xy[1]
    yaw = math.atan2(dy, dx)
    return target_xy[0] - standoff * math.cos(yaw), target_xy[1] - standoff * math.sin(yaw), yaw


def correction(cuboid, standoff):
    """The base move (forward m, left m, turn rad, base frame now) that puts the object at (standoff, 0):
    face it, then stand standoff short of it (as roomrunner_perception wrist_align.correction)."""
    ax, ay = cuboid
    turn = math.atan2(ay, ax)
    distance = math.hypot(ax, ay) - standoff
    return distance * math.cos(turn), distance * math.sin(turn), turn


def wait_for(future, timeout):
    """Block this worker thread until a future completed by the executor's threads is done."""
    start = time.monotonic()
    while not future.done():
        if time.monotonic() - start > timeout:
            raise Timeout()
        time.sleep(0.02)
    return future.result()


class MissionFSM(Node):
    def __init__(self):
        super().__init__("mission_fsm")
        for name, default in (("places_file", ""), ("standoff", 0.24), ("position_tolerance", 0.03),
                              ("yaw_tolerance", 0.05), ("max_retries", 2), ("pose_timeout", 2.0), ("blocked_map", ""),
                              ("wrist_align", False), ("align_tolerance", 0.015), ("align_turn", False),
                              ("turn_speed", 8.0), ("center_tolerance", 20.0), ("search_angle", 360.0),
                              ("pick_tries", 3), ("wrist_target", [412.0, 150.0]), ("wrist_tolerance", 25.0),
                              ("creep_speed", 0.03), ("approach_x", 0.255), ("approach_tolerance", 0.012),
                              ("held_min_area", 4000.0), ("max_cube_distance", 0.6), ("max_creep", 0.15)):
            self.declare_parameter(name, default)
        self.places = {}
        if self.get_parameter("places_file").value:
            with open(self.get_parameter("places_file").value) as f:
                self.places = yaml.safe_load(f).get("places", {})

        self.objects, self.robot, self.robot_time = {}, None, 0.0
        self.path = None
        self.final_goal = None                # the stop point next to an object (map), for the final approach
        self.wrist_seen, self.wrist_time = {}, 0.0   # wrist_objects: name -> (x, y) in the base frame
        self.pick_in_base = None              # the object in the base frame after the wrist alignment
        self.aligned_at = None                # align_turn: the object the base has turned to; until it is picked,
                                              # retries pick again from here (no driving, no turning)
        self.state, self.detail, self.leg, self.busy = "IDLE", "", -1, False
        group = ReentrantCallbackGroup()
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.create_subscription(TaskSpec, "task_spec", self.on_task, 10, callback_group=group)
        self.create_subscription(ObjectPoseArray, "objects", self.on_objects, latched, callback_group=group)
        self.create_subscription(PoseStamped, "robot_pose", self.on_pose, 10, callback_group=group)
        self.room_map = None                  # experimental: (grid, origin, resolution) of blocked_map
        if self.get_parameter("blocked_map").value:
            self.create_subscription(OccupancyGrid, self.get_parameter("blocked_map").value, self.on_room_map,
                                     latched, callback_group=group)
        self.front_seen, self.front_time = {}, 0.0      # front_blobs: name -> (column, row) in pixels
        if self.get_parameter("align_turn").value:
            self.create_subscription(ObjectPoseArray, "front_blobs", self.on_front, 10, callback_group=group)
            self.create_subscription(ObjectPoseArray, "wrist_blobs", self.on_wrist_blobs, 10, callback_group=group)
            self.create_subscription(ObjectPoseArray, "front_objects", self.on_front_objects, 10, callback_group=group)
            self.command_pub = self.create_publisher(Float64MultiArray, "base_commands", 10)
        self.wrist_blobs, self.wrist_blobs_time, self.wrist_areas = {}, 0.0, {}
        self.front_objects, self.front_objects_time = {}, 0.0   # name -> (x ahead m, y left m, too_close)
        if self.get_parameter("wrist_align").value:
            self.create_subscription(ObjectPoseArray, "wrist_objects", self.on_wrist, 10, callback_group=group)
        self.held = None                      # the block in the gripper (after a pick, until a place/drop)
        self.held_pub = self.create_publisher(String, "held_object", latched)    # "" = gripper empty
        self.held_pub.publish(String(data=""))
        self.status_pub = self.create_publisher(MissionStatus, "mission_status", 10)
        self.path_pub = self.create_publisher(Path, "planned_path", 10)
        self.refresh_client = self.create_client(Trigger, "refresh_map", callback_group=group)
        self.plan_client = self.create_client(PlanPath, "plan_path", callback_group=group)
        self.nav_client = ActionClient(self, NavigateTo, "navigate_to", callback_group=group)
        self.pick_client = ActionClient(self, PickPlace, "pick_place", callback_group=group)
        self.create_timer(1.0, self.publish_status, callback_group=group)
        self.get_logger().info("Mission FSM ready. Waiting for a task_spec.")

    # ---- inputs and status ---------------------------------------------------------------------
    def on_objects(self, msg):
        seen = {o.name: o for o in msg.objects}
        hidden = [name for name in self.objects if name not in seen]
        self.objects = remember(self.objects, seen, self.robot[:2] if self.robot else None,
                                lambda o: (o.pose.position.x, o.pose.position.y))
        kept = [name for name in hidden if name in self.objects]
        if kept:
            self.get_logger().info(f"not seen but kept (the robot is next to them): {kept}")

    def on_front(self, msg):
        self.front_seen = {o.name: (o.pose.position.x, o.pose.position.y) for o in msg.objects}
        self.front_time = time.monotonic()

    def on_front_objects(self, msg):
        self.front_objects = {o.name: (o.pose.position.x, o.pose.position.y, o.kind == "too_close") for o in msg.objects}
        self.front_objects_time = time.monotonic()

    def creep_to_standoff(self, target):
        """Creep straight forward or back (no turning) until the front camera sees the object approach_x ahead.
        Never moves while the object is not seen; at most 0.4 m. Returns True when it got there."""
        goal, tolerance = self.get_parameter("approach_x").value, self.get_parameter("approach_tolerance").value
        speed, start, done, seen = self.get_parameter("creep_speed").value, time.monotonic(), False, None
        x0, y0 = self.robot[:2]
        try:
            while time.monotonic() - start < 25.0 and math.dist(self.robot[:2], (x0, y0)) < \
                    self.get_parameter("max_creep").value:
                if time.monotonic() - self.front_objects_time > 1.5 or target not in self.front_objects:
                    self.turn(0.0)
                    if time.monotonic() - start > 3.0 and seen is None:
                        break                        # never seen: do not drive blind
                    time.sleep(0.1)
                    continue
                seen = self.front_objects[target]
                x, _, too_close = seen
                if not too_close and abs(x - goal) < tolerance:
                    done = True
                    break
                self.turn(0.0, -speed if too_close or x < goal else speed)   # straight, no turning
                time.sleep(0.1)
        finally:
            for _ in range(3):
                self.turn(0.0)
                time.sleep(0.05)
        time.sleep(0.5)
        last = self.front_objects.get(target)
        self.get_logger().info(f"front camera: {target} " + ("not seen" if last is None else
                               f"{100 * last[0]:.1f} cm ahead{' (too close to measure)' if last[2] else ''}") +
                               f", want {100 * goal:.1f}: {'in place' if done else 'not in place'}; moved "
                               f"{100 * math.dist(self.robot[:2], (x0, y0)):.0f} cm")
        if done:
            self.pick_in_base = (last[0], 0.0)
        elif last is not None and not last[2]:
            self.pick_in_base = (last[0], last[1])   # measured: the pick server refuses it outside ACT's area
            return 0.19 <= last[0] <= 0.29 and abs(last[1]) <= 0.08   # well inside ACT's trained area: pick
        return done

    def on_wrist_blobs(self, msg):
        self.wrist_blobs = {o.name: (o.pose.position.x, o.pose.position.y) for o in msg.objects}
        self.wrist_areas = {o.name: o.pose.position.z for o in msg.objects}
        self.wrist_blobs_time = time.monotonic()

    def on_wrist(self, msg):
        self.wrist_seen = {o.name: (o.pose.position.x, o.pose.position.y) for o in msg.objects}
        self.wrist_time = time.monotonic()

    def on_room_map(self, msg):
        info = msg.info
        grid = np.array(msg.data, np.int8).reshape(info.height, info.width)
        self.room_map = (grid, (info.origin.position.x, info.origin.position.y), info.resolution)

    def on_pose(self, msg):
        self.robot = (msg.pose.position.x, msg.pose.position.y, yaw_of(msg.pose))
        self.robot_time = time.monotonic()

    def on_task(self, spec):
        if self.busy:
            self.get_logger().warn("A mission is already running; request ignored.")
            return
        self.busy = True
        steps = [(s.skill, s.target) for s in spec.steps]
        threading.Thread(target=self.run, args=(spec.request, steps), daemon=True).start()

    def on_state(self, state, detail, leg):
        self.state, self.detail, self.leg = state, detail, leg
        self.get_logger().info(f"[{state}] {detail}")
        self.publish_status()

    def publish_status(self):
        msg = MissionStatus(state=self.state, step_index=self.leg, detail=self.detail, success=self.state == "DONE")
        msg.header.stamp = self.get_clock().now().to_msg()
        self.status_pub.publish(msg)

    def run(self, request, steps):
        self.aligned_at = None
        try:
            final, detail = run_mission(steps, self, MissionStateMachine(self.get_parameter("max_retries").value),
                                        self.on_state, request)
            self.get_logger().info(f"{request!r}: {final}, {detail}")
        except Exception as error:   # never leave the robot in a half-run mission without saying so
            self.on_state("FAILED", f"internal error: {error}", self.leg)
        finally:
            time.sleep(1.0)
            self.on_state("IDLE", "", -1)
            self.busy = False

    # ---- skills (see mission.py) ---------------------------------------------------------------
    def refresh_map(self):
        if not self.refresh_client.service_is_ready():
            return   # no overhead camera (stub mode): the latched map is used as it is
        try:
            wait_for(self.refresh_client.call_async(Trigger.Request()), timeout=10.0)
            time.sleep(0.5)      # a robot-top tag in the new picture may re-seed the pose (overhead_reseed)
        except Timeout:
            self.get_logger().warn("refresh_map timed out; using the last map")

    def check(self, steps):
        kinds = {name: obj.kind for name, obj in self.objects.items()}
        return validate(steps, kinds, set(self.places), held=self.held)

    def set_held(self, name):
        self.held = name
        self.held_pub.publish(String(data=name or ""))

    def target_pose(self, name):
        if name in self.objects:
            p = self.objects[name].pose
            return (p.position.x, p.position.y), yaw_of(p), True
        place = self.places[name]
        return (place["x"], place["y"]), place["yaw"], False

    def plan(self, target):
        if self.robot is None:
            return False, "no robot pose"
        xy, yaw, is_object = self.target_pose(target)
        goal = approach_pose(self.robot[:2], xy, self.get_parameter("standoff").value) if is_object else (*xy, yaw)
        self.final_goal = goal if is_object else None
        if not self.plan_client.wait_for_service(timeout_sec=5.0):
            return False, "plan_path service not available"
        try:
            reply = wait_for(self.plan_client.call_async(
                PlanPath.Request(start=pose_stamped(*self.robot), goal=pose_stamped(*goal))), timeout=10.0)
        except Timeout:
            return False, "plan_path timed out"
        if not reply.success:
            return False, reply.message
        self.path = reply.path
        self.path_pub.publish(reply.path)
        return True, f"{reply.length:.2f} m"

    def navigate(self, target, on_arrived):
        if self.get_parameter("align_turn").value and target == self.aligned_at:
            self.get_logger().info(f"already turned to {target}: picking again from here (the base does not move)")
            on_arrived()
            return "aligned"
        status = self.drive(self.path, on_arrived)
        if status == "aligned" and self.final_goal is not None and self.robot is not None and needs_final_approach(
                self.robot[:2], self.final_goal[:2], self.get_parameter("position_tolerance").value):
            # A* stopped at the nearest free cell outside the target's own grown obstacle: drive the rest straight
            straight = Path(header=self.path.header, poses=[pose_stamped(*self.robot), pose_stamped(*self.final_goal)])
            status = self.drive(straight, lambda: None)
        self.pick_in_base = None
        if self.held is not None:
            return status                     # going there to drop the held block: no turning to face it
        if status == "aligned" and self.final_goal is not None and self.get_parameter("align_turn").value:
            if self.turn_to_face(target):
                self.aligned_at = target                  # one turn per object: retries stay here
            else:
                self.aligned_at = None                    # not lined up: the retry plans and turns again
                return "nav_failed"
        elif status == "aligned" and self.final_goal is not None and self.get_parameter("wrist_align").value:
            self.align_with_wrist(target)
        return status

    def seen_in_gripper(self, target):
        """The wrist camera sees the object big (held between the jaws) within 2 s."""
        start = time.monotonic()
        while time.monotonic() - start < 2.0:
            if time.monotonic() - self.wrist_blobs_time < 0.5 and \
                    self.wrist_areas.get(target, 0.0) >= self.get_parameter("held_min_area").value:
                return True
            time.sleep(0.1)
        self.get_logger().info(f"wrist camera: {target} area {self.wrist_areas.get(target, 0):.0f} px")
        return False

    def turn(self, deg_per_s, forward=0.0):
        self.command_pub.publish(Float64MultiArray(data=[float(forward), 0.0, float(deg_per_s)]))

    def creep_to_wrist_target(self, target):
        """Creep straight forward or back slowly (no turning) until the object sits at wrist_target's row in
        the wrist camera's picture, i.e. at the right distance for ACT. Returns True when it got there."""
        (u0, v0), tolerance = self.get_parameter("wrist_target").value, self.get_parameter("wrist_tolerance").value
        speed, start, done = self.get_parameter("creep_speed").value, time.monotonic(), False
        try:
            while time.monotonic() - start < 25.0:
                if time.monotonic() - self.wrist_blobs_time > 0.5 or target not in self.wrist_blobs:
                    self.turn(0.0, speed)          # not in the wrist picture yet: it is further ahead
                    time.sleep(0.1)
                    continue
                u, v = self.wrist_blobs[target]
                if abs(v - v0) < tolerance:
                    done = True                    # the distance is right (the turn already centred it)
                    break
                self.turn(0.0, speed if v < v0 else -speed)       # straight forward or back, no turning
                time.sleep(0.1)
        finally:
            for _ in range(3):
                self.turn(0.0)
                time.sleep(0.05)
        time.sleep(0.5)
        where = self.wrist_blobs.get(target)
        self.get_logger().info(f"wrist camera: {target} at {where} px (want {u0:.0f}, {v0:.0f}): "
                               f"{'in place' if done else 'not in place'}")
        return done

    def turn_to_face(self, target, width=640):
        """Turn slowly on the spot until the target is in the middle of the front camera's picture. Searches
        first towards where the map says it is, up to search_angle each way. The base stops either way."""
        speed, tolerance = self.get_parameter("turn_speed").value, self.get_parameter("center_tolerance").value
        limit = math.radians(self.get_parameter("search_angle").value)
        xy, _, _ = self.target_pose(target)
        x, y, yaw0 = self.robot
        bearing = math.atan2(math.sin(math.atan2(xy[1] - y, xy[0] - x) - yaw0), math.cos(math.atan2(xy[1] - y, xy[0] - x) - yaw0))
        direction = 1.0 if bearing >= 0 else -1.0
        swept, last_yaw, start, centred = 0.0, yaw0, time.monotonic(), False
        self.get_logger().info(f"turning to find {target} in the front camera (map says {math.degrees(bearing):+.0f} deg)")
        try:
            while time.monotonic() - start < math.degrees(limit) / speed + 30.0:
                near = self.front_objects.get(target)    # only the cube that is near (not a red thing far away)
                fresh = (time.monotonic() - self.front_time < 1.5 and target in self.front_seen
                         and time.monotonic() - self.front_objects_time < 1.5 and near is not None
                         and near[0] < self.get_parameter("max_cube_distance").value)
                if fresh:
                    error = self.front_seen[target][0] - width / 2           # px, + = right of the middle
                    if abs(error) < tolerance:
                        centred = True
                        break
                    rate = -max(6.0, min(speed, 0.05 * abs(error))) * math.copysign(1.0, error)   # 6: above the deadband
                    self.turn(rate)
                else:
                    step = math.atan2(math.sin(self.robot[2] - last_yaw), math.cos(self.robot[2] - last_yaw))
                    swept, last_yaw = swept + direction * step, self.robot[2]
                    if swept > limit:
                        break                                         # a full search without seeing it
                    self.turn(direction * speed)
                time.sleep(0.1)
        finally:
            for _ in range(3):
                self.turn(0.0)
                time.sleep(0.05)
        time.sleep(0.5)
        turned = math.degrees(math.atan2(math.sin(self.robot[2] - yaw0), math.cos(self.robot[2] - yaw0)))
        if not centred:
            self.get_logger().warn(f"{target} not found within {self.get_parameter('max_cube_distance').value} m "
                                   f"by the front camera (turned {turned:+.0f} deg)")
            return False
        self.get_logger().info(f"{target} centred in the front camera after turning {turned:+.0f} deg")
        return self.creep_to_standoff(target)

    def align_with_wrist(self, target):
        """Move the base so the object is `standoff` straight ahead, as the wrist camera sees it (up to 3 tries)."""
        standoff, tolerance = self.get_parameter("standoff").value, self.get_parameter("align_tolerance").value
        for attempt in range(3):
            asked = time.monotonic()
            time.sleep(0.6)                                  # a picture taken after the base stopped
            while time.monotonic() - asked < 3.0 and (self.wrist_time < asked + 0.5 or target not in self.wrist_seen):
                time.sleep(0.05)
            if target not in self.wrist_seen or self.robot is None:
                self.get_logger().warn(f"wrist camera does not see {target}: picking from the map position")
                return
            ax, ay = self.wrist_seen[target]
            forward, left, turn = correction((ax, ay), standoff)
            self.get_logger().info(f"wrist camera: {target} at {100 * ax:.1f} cm ahead, {100 * ay:+.1f} cm left "
                                   f"(want {100 * standoff:.0f}, 0)")
            self.pick_in_base = (ax, ay)
            if math.hypot(ax - standoff, ay) < tolerance:
                return
            x, y, yaw = self.robot
            c, s = math.cos(yaw), math.sin(yaw)
            goal = (x + c * forward - s * left, y + s * forward + c * left, yaw + turn)
            path = Path(poses=[pose_stamped(*self.robot), pose_stamped(*goal)])
            path.header.frame_id = "map"
            self.drive(path, lambda: None, position_tolerance=0.01, yaw_tolerance=0.03)
        if target in self.wrist_seen:
            self.pick_in_base = self.wrist_seen[target]

    def drive(self, path, on_arrived, position_tolerance=None, yaw_tolerance=None):
        goal = NavigateTo.Goal(path=path,
                               position_tolerance=position_tolerance or self.get_parameter("position_tolerance").value,
                               yaw_tolerance=yaw_tolerance or self.get_parameter("yaw_tolerance").value)
        arrived = []

        def on_feedback(message):
            if not arrived and message.feedback.distance_remaining < goal.position_tolerance:
                arrived.append(True)
                on_arrived()

        if not self.nav_client.wait_for_server(timeout_sec=5.0):
            return "nav_failed"
        try:
            handle = wait_for(self.nav_client.send_goal_async(goal, feedback_callback=on_feedback), timeout=5.0)
        except Timeout:
            return "nav_failed"
        if not handle.accepted:
            return "nav_failed"
        result_future = handle.get_result_async()
        pose_timeout, start = self.get_parameter("pose_timeout").value, time.monotonic()
        points = [(p.pose.position.x, p.pose.position.y) for p in path.poses]
        checked = start
        while not result_future.done():
            if (not arrived and self.room_map is not None and self.robot is not None
                    and time.monotonic() - checked > 0.5):
                checked = time.monotonic()
                if path_blocked(*self.room_map, points, self.robot[:2]):
                    handle.cancel_goal_async()
                    stop = time.monotonic()
                    while not result_future.done() and time.monotonic() - stop < 3.0:
                        time.sleep(0.05)          # let the follower stop this drive before the next one
                    self.get_logger().info("New obstacle on the path ahead: planning again.")
                    return "path_blocked"
            if time.monotonic() - self.robot_time > pose_timeout:
                handle.cancel_goal_async()
                return "localization_lost"
            if time.monotonic() - start > 300.0:
                handle.cancel_goal_async()
                return "nav_failed"
            time.sleep(0.05)
        return "aligned" if result_future.result().result.success else "nav_failed"

    def manipulate(self, skill, target):
        xy, yaw, _ = self.target_pose(target)
        goal = PickPlace.Goal(mode=skill, object_name=target, target=pose_stamped(*xy, yaw))
        if skill == "pick" and self.pick_in_base is not None:     # measured by the wrist camera, base frame
            goal.target = pose_stamped(*self.pick_in_base, 0.0)
            goal.target.header.frame_id = "base"
        if not self.pick_client.wait_for_server(timeout_sec=5.0):
            return False
        tries = self.get_parameter("pick_tries").value if skill == "pick" else 1
        for attempt in range(1, tries + 1):
            try:
                handle = wait_for(self.pick_client.send_goal_async(goal), timeout=5.0)
                if handle.accepted and wait_for(handle.get_result_async(), timeout=120.0).result.success:
                    if skill == "pick" and self.get_parameter("align_turn").value and not self.seen_in_gripper(target):
                        self.get_logger().warn(f"gripper reading says holding, but the wrist camera does not see "
                                               f"{target} in the gripper: counted as a miss")
                    else:
                        if skill == "pick":
                            self.aligned_at = None
                        self.set_held(target if skill == "pick" else None)
                        return True
            except Timeout:
                pass
            if attempt < tries:
                self.get_logger().info(f"{skill} {target} failed (try {attempt} of {tries}): trying again from here")
        return False


def main():
    rclpy.init()
    node = MissionFSM()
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
