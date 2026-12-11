"""Pick and place action server, on top of the Assignment 03 EEControl node (inverse_kinematics).

Action server:
    pick_place     roomrunner_interfaces/PickPlace: mode ("pick" or "place"), object name, target pose (map;
                   or the base frame when its frame_id is "base", for bench tests with try_pick)
Subscribes:
    robot_pose     geometry_msgs/PoseStamped (map): where the base is, to turn the target into the base frame
    arm_state      std_msgs/Float64MultiArray: 5 joint angles (deg) and the gripper (%), from robot_node
    arm_commands   std_msgs/Float64MultiArray: what the IK node sent, to know it accepted a target
    objects        roomrunner_interfaces/ObjectPoseArray (map): to find a free spot on the tray
Publishes:
    ik_target      geometry_msgs/PoseStamped (base frame): fingertip targets for the Assignment 03 IK node
    arm_commands   std_msgs/Float64MultiArray: only the travel pose (fold_arm), when the IK node is idle
Parameters:
    mode           "stub" (default: report phases, move nothing), "real" (scripted pick and place through the
                   Assignment 03 IK node) or "act" (picks by the trained ACT policy, places scripted as in "real")
    settings_file  manipulation.yaml (heights, gripper values, reach, timings, tray slots)
    phase_time     s per phase in stub mode (default 0.5)
    stub_fail_rate fraction of stub picks that report a missed grasp, to try the mission's RETRY (default 0)
    policy_path    mode act: the trained ACT checkpoint (default ~/roomrunner_data/act_pick/checkpoints/last/
                   pretrained_model); act_steps (450: the recordings' 15 s at 30 Hz), act_rate (Hz, at most; 30), act_duration (s, a safety limit, 120)
    front_topic, wrist_topic   mode act: the cameras' sensor_msgs/Image topics (default camera/image, the
                   Assignment 04 camera_node, and wrist_camera/image); only the cameras the policy uses are needed
    fold_arm       true: fold the arm into travel_pose (manipulation.yaml) at the start and after every pick
                   or place, and wait until it is there, so the base never drives with the arm stretched out
                   (default false; robot.launch.py arm:=real and sim.launch.py turn it on)

In real mode every arm command goes through the Assignment 03 IK node, the gripper too: before a phase
that changes the gripper, this node sets the IK node's own "gripper" parameter, then sends the target.
So only one node publishes /arm_commands while a pick or place runs; the travel pose is a joint pose and is
sent by this node itself, only between them (the IK node publishes only when it gets a target).

Checks in real mode (grasp.py): every phase target is tried with the Assignment 03 IK function before the
arm moves (fails early when out of reach); each phase waits until arm_state reaches the IK node's command
(or phase_timeout); after the lift, the gripper reading tells whether the block is held, otherwise the
pick fails with "missed" and the mission FSM retries. A place on a tray goes to the first free slot.
"""
import math
import random
from pathlib import Path
import threading
import time

import numpy as np
import rclpy
import yaml
from geometry_msgs.msg import PoseStamped
from rclpy.action import ActionServer
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.parameter_client import AsyncParameterClient
from sensor_msgs.msg import Image
from std_msgs.msg import Float64MultiArray

from roomrunner_interfaces.action import PickPlace
from roomrunner_interfaces.msg import ObjectPoseArray
from roomrunner_manipulation.grasp import (act_holding, act_region_problem, arm_reached, free_slot, holding, in_reach,
                                           object_in_base, pick_sequence, place_sequence, unreachable,
                                           with_grasp_offset)

STUB_PHASES = {"pick": ["approach", "descend", "grasp", "lift"], "place": ["carry", "lower", "release", "retreat"]}


def yaw_of(q):
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))


def resize_to(rgb, shape):
    """The picture at the size the policy was trained on (shape: channels, height, width)."""
    _, height, width = shape
    if rgb.shape[:2] == (height, width):
        return rgb
    import cv2
    return cv2.resize(rgb, (width, height), interpolation=cv2.INTER_AREA)


def load_ik():
    """The Assignment 03 inverse_kinematics function, or None if it cannot be imported here."""
    try:
        from arm_control.kinematics import inverse_kinematics
        return inverse_kinematics
    except ImportError:
        return None


class PickPlaceServer(Node):
    def __init__(self):
        super().__init__("pick_place_server")
        self.declare_parameter("mode", "stub")
        self.declare_parameter("settings_file", "")
        self.declare_parameter("phase_time", 0.5)
        self.declare_parameter("stub_fail_rate", 0.0)
        self.declare_parameter("fold_arm", False)
        self.declare_parameter("policy_path", "~/roomrunner_data/act_pick/checkpoints/last/pretrained_model")
        self.declare_parameter("act_duration", 120.0)   # s: only a safety limit now (act_steps sets the length)
        self.declare_parameter("act_steps", 450)        # policy steps per pick: the recorded episodes' 15 s at 30 Hz
        self.declare_parameter("hold_after_pick", True)  # ACT pick: keep the arm where ACT ended (cube lifted)
        self.declare_parameter("act_rate", 30.0)
        self.declare_parameter("front_topic", "camera/image")
        self.declare_parameter("wrist_topic", "wrist_camera/image")
        self.mode = self.get_parameter("mode").value
        self.settings = self.load_settings()
        group = ReentrantCallbackGroup()
        self.lock = threading.Lock()
        self.robot = self.arm_state = None
        self.arm_state_time = 0.0
        self.last_command, self.command_time = None, 0.0
        self.objects = {}
        self.held = None
        self.create_subscription(PoseStamped, "robot_pose", self.on_pose, 10, callback_group=group)
        self.create_subscription(Float64MultiArray, "arm_state", self.on_arm_state, 10, callback_group=group)
        self.create_subscription(Float64MultiArray, "arm_commands", self.on_arm_command, 10, callback_group=group)
        self.create_subscription(ObjectPoseArray, "objects", self.on_objects, 10, callback_group=group)
        self.target_pub = self.create_publisher(PoseStamped, "ik_target", 10)
        self.arm_pub = self.create_publisher(Float64MultiArray, "arm_commands", 10)
        self.ik_params = AsyncParameterClient(self, "inverse_kinematics", callback_group=group)
        self.gripper = None
        self.ik = load_ik() if self.mode in ("real", "act") else None
        self.images = {}                              # camera -> (RGB image, time), for the ACT policy
        self.policy = None
        if self.mode == "act":
            from roomrunner_manipulation.act_policy import ActPolicy
            path = Path(self.get_parameter("policy_path").value).expanduser()
            if not path.exists():
                raise RuntimeError(f"mode act: no ACT policy at {path} (train it, or make a test one: "
                                   "il/make_test_policy.py)")
            self.policy = ActPolicy(path)
            for camera in self.policy.cameras:
                topic = self.get_parameter(f"{camera}_topic").value
                self.create_subscription(Image, topic, lambda m, c=camera: self.on_image(c, m), 2,
                                         callback_group=group)
            self.get_logger().info(f"ACT policy from {path}, cameras {self.policy.cameras}.")
        if self.mode in ("real", "act") and self.ik is None:
            self.get_logger().warn("Cannot import arm_control.kinematics: targets are not checked before moving.")
        self.server = ActionServer(self, PickPlace, "pick_place", self.execute, callback_group=group)
        if self.get_parameter("fold_arm").value:
            self.fold_timer = self.create_timer(2.0, self.fold_at_start, callback_group=group)
        self.get_logger().info(f"Pick and place server ready ({self.mode} mode).")

    def fold_at_start(self):
        self.fold_timer.cancel()
        self.fold()
        self.get_logger().info("Arm folded into the travel pose.")

    def fold(self):
        """Send the travel pose (joints from manipulation.yaml, gripper closed) and wait until the arm is there
        (or settle_time; without arm_state, e.g. no robot, only send it)."""
        s = self.settings
        command = [float(v) for v in s["travel_pose"]] + [float(s["gripper_closed"])]
        start = time.monotonic()
        while time.monotonic() - start < s.get("settle_time", 4.0):
            self.arm_pub.publish(Float64MultiArray(data=command))
            time.sleep(0.2)
            with self.lock:
                state = self.arm_state
            if state is not None and arm_reached(state, command, 5.0):
                return True
        return False

    def move_arm(self, command, step_deg=3.0, period=0.05):
        """Go to the joint command in small steps (step_deg per period on each joint) so a long swing is slow and
        smooth, then wait until the arm is there (settle_time). Returns True when it arrived."""
        with self.lock:
            state = self.arm_state
        if state is not None:
            current = list(state)
            while not arm_reached(current, command, step_deg):
                current = [c + max(-step_deg, min(step_deg, t - c)) for c, t in zip(current, command)]
                self.arm_pub.publish(Float64MultiArray(data=[float(v) for v in current]))
                time.sleep(period)
        start = time.monotonic()
        while time.monotonic() - start < self.settings.get("settle_time", 4.0):
            self.arm_pub.publish(Float64MultiArray(data=[float(v) for v in command]))
            time.sleep(0.1)
            with self.lock:
                state = self.arm_state
            if state is not None and arm_reached(state, command, 5.0):
                return True
        return False

    def run_drop(self, goal_handle, goal):
        """The drop for mode act (ACT was trained to pick only): turn the shoulder pan (motor 1) by drop_pan_deg
        to the side, open the gripper, wait, close it again and turn back; the travel pose follows (fold_arm).
        The held block lands next to the robot at the place the mission drove to."""
        s = self.settings
        with self.lock:
            state = self.arm_state
        if state is None:
            raise RuntimeError("no arm_state: is robot_node running?")
        pan = float(s.get("drop_pan_deg", 90.0))
        side = list(state)
        side[0] = max(-110.0, min(110.0, state[0] + pan))
        goal_handle.publish_feedback(PickPlace.Feedback(phase="turn"))
        self.move_arm(side)
        goal_handle.publish_feedback(PickPlace.Feedback(phase="release"))
        opened = side[:5] + [float(s.get("drop_gripper_open", s["gripper_open"]))]
        self.move_arm(opened, step_deg=5.0)
        time.sleep(float(s.get("drop_wait", 1.0)))
        goal_handle.publish_feedback(PickPlace.Feedback(phase="return"))
        self.move_arm(side[:5] + [float(s["gripper_closed"])], step_deg=5.0)
        back = side[:5] + [float(s["gripper_closed"])]
        back[0] = state[0]
        self.move_arm(back)
        self.get_logger().info(f"dropped {goal.object_name}: pan {state[0]:.0f} -> {side[0]:.0f} deg, gripper opened")

    def load_settings(self):
        """manipulation.yaml, read again for every goal so edits apply without a restart (try_pick)."""
        path = self.get_parameter("settings_file").value
        if not path:
            return {}
        with open(path) as f:
            return yaml.safe_load(f)

    def on_pose(self, msg):
        self.robot = (msg.pose.position.x, msg.pose.position.y, yaw_of(msg.pose.orientation))

    def on_arm_state(self, msg):
        with self.lock:
            self.arm_state = list(msg.data)
            self.arm_state_time = time.monotonic()

    def on_arm_command(self, msg):
        with self.lock:
            self.last_command, self.command_time = list(msg.data), time.monotonic()

    def on_image(self, camera, msg):
        frame = np.frombuffer(msg.data, np.uint8).reshape(msg.height, msg.width, 3)
        rgb = frame if msg.encoding == "rgb8" else frame[:, :, ::-1]          # the policy was trained on RGB
        with self.lock:
            self.images[camera] = (rgb, time.monotonic())

    def on_objects(self, msg):
        self.objects = {o.name: (o.kind, o.pose.position.x, o.pose.position.y, yaw_of(o.pose.orientation))
                        for o in msg.objects}

    def execute(self, goal_handle):
        goal = goal_handle.request
        result = PickPlace.Result()
        if goal.mode not in STUB_PHASES:
            goal_handle.abort()
            result.message = f"unknown mode {goal.mode!r}"
            return result
        try:
            self.settings = self.load_settings()
            if self.mode == "stub":
                self.run_stub(goal_handle, goal)
            elif self.mode == "act" and goal.mode == "pick":
                self.run_act(goal_handle, goal)
            elif self.mode == "act" and goal.mode == "place":
                self.run_drop(goal_handle, goal)
            else:
                self.run_real(goal_handle, goal)
        except RuntimeError as error:
            self.fold_if_asked()
            goal_handle.abort()
            result.message = str(error)
            self.get_logger().warn(f"{goal.mode} {goal.object_name} failed: {error}")
            return result
        if not (goal.mode == "pick" and self.mode == "act" and self.get_parameter("hold_after_pick").value):
            self.fold_if_asked()      # folding down with a cube in the gripper hits the front camera
        self.held = goal.object_name if goal.mode == "pick" else None
        goal_handle.succeed()
        result.success = True
        result.message = f"{goal.mode} {goal.object_name} done" + (" (stub)" if self.mode == "stub" else "")
        return result

    def fold_if_asked(self):
        if self.get_parameter("fold_arm").value and not self.fold():
            self.get_logger().warn("The arm did not reach the travel pose in time.")

    def run_stub(self, goal_handle, goal):
        for phase in STUB_PHASES[goal.mode]:
            goal_handle.publish_feedback(PickPlace.Feedback(phase=phase))
            time.sleep(self.get_parameter("phase_time").value)
        if goal.mode == "pick" and random.random() < self.get_parameter("stub_fail_rate").value:
            raise RuntimeError(f"missed {goal.object_name} (stub_fail_rate)")

    def run_act(self, goal_handle, goal):
        """A pick by the ACT policy: check the object is where it was trained, run act_steps policy steps (the
        recorded episodes' length) at up to act_rate Hz from the cameras and /arm_state, then check the grasp with
        the gripper reading. Counted in steps, not seconds: each new action chunk takes the network ~1 s on the
        mini PC (much more when the CPU is busy), and a time limit cut the motion off before the grasp."""
        s = self.settings
        if self.robot is None and goal.target.header.frame_id != "base":
            raise RuntimeError("no robot_pose")
        target_xy = ((goal.target.pose.position.x, goal.target.pose.position.y) if goal.target.header.frame_id == "base"
                     else object_in_base(self.robot, (goal.target.pose.position.x, goal.target.pose.position.y)))
        problem = act_region_problem(target_xy, s.get("act_region", {}))
        if problem:
            raise RuntimeError(problem)
        rate, duration = self.get_parameter("act_rate").value, self.get_parameter("act_duration").value
        steps = self.get_parameter("act_steps").value
        self.policy.reset()
        goal_handle.publish_feedback(PickPlace.Feedback(phase="act"))
        start, command, done, slowest, stale_state = time.monotonic(), None, 0, 0.0, 0
        while done < steps and time.monotonic() - start < duration:
            tick = time.monotonic()
            with self.lock:
                state, images = self.arm_state, dict(self.images)
            if state is None:
                raise RuntimeError("no arm_state: is robot_node running?")
            stale = [c for c in self.policy.cameras if c not in images or tick - images[c][1] > 0.5]
            if stale:                 # a camera can hiccup for a moment (USB, CPU load): wait up to 2 s for it
                if any(c not in images or tick - images[c][1] > 2.0 for c in stale):
                    raise RuntimeError(f"no fresh picture from the {stale} camera(s)")
                time.sleep(0.05)
                continue
            if tick - self.arm_state_time > 0.3:
                stale_state += 1                     # robot_node skipped reads (servo bus errors)
            frames = ({c: resize_to(images[c][0], self.policy.image_shapes[c]) for c in self.policy.cameras}
                      if self.policy.needs_images() else {c: None for c in self.policy.cameras})
            command = self.policy.step(frames, state)
            done += 1
            slowest = max(slowest, time.monotonic() - tick)
            self.arm_pub.publish(Float64MultiArray(data=[float(v) for v in command]))
            time.sleep(max(0.0, 1.0 / rate - (time.monotonic() - tick)))
        self.get_logger().info(f"ACT: {done} of {steps} steps in {time.monotonic() - start:.1f} s (slowest step "
                               f"{slowest:.2f} s, {stale_state} steps with an old arm_state)")
        time.sleep(s.get("gripper_settle", 0.5))
        with self.lock:
            reading = self.arm_state[5]
        if command is None or not act_holding(command[5], reading, s):
            last = "none" if command is None else f"{command[5]:.1f} %"
            raise RuntimeError(f"missed {goal.object_name} (ACT): last gripper command {last}, reading {reading:.1f} %")

    def place_xy(self, goal):
        """Where to put the held object down (map): a free slot when placing on a tray, else the target."""
        target = (goal.target.pose.position.x, goal.target.pose.position.y)
        tray = self.objects.get(goal.object_name)
        if goal.mode != "place" or tray is None or tray[0] != "tray" or not self.settings.get("tray_slots"):
            return target
        others = [(x, y) for name, (kind, x, y, _) in self.objects.items() if name not in (goal.object_name, self.held)]
        slot = free_slot(tray[1:], self.settings["tray_slots"], others, self.settings["slot_clearance"])
        if slot is None:
            raise RuntimeError(f"{goal.object_name} is full")
        return slot

    def run_real(self, goal_handle, goal):
        s = self.settings
        with self.lock:
            arm_state = self.arm_state
        if arm_state is None:
            raise RuntimeError("no arm_state: is robot_node running?")
        if goal.target.header.frame_id == "base":       # bench tests (try_pick): already in the base frame
            target_xy = (goal.target.pose.position.x, goal.target.pose.position.y)
        elif self.robot is None:
            raise RuntimeError("no robot_pose")
        else:
            target_xy = object_in_base(self.robot, self.place_xy(goal))
        if not in_reach(target_xy, s["shoulder"], s["min_reach"], s["max_reach"]):
            raise RuntimeError(f"target at {target_xy[0]:.2f}, {target_xy[1]:.2f} m (base frame) is out of reach")
        if goal.mode == "pick":
            phases = pick_sequence(with_grasp_offset(target_xy, s["shoulder"], s.get("grasp_offset", (0, 0))), s)
        else:
            phases = place_sequence(target_xy, s)
        if self.ik is not None:
            bad = unreachable(phases, self.ik, arm_state[:5])
            if bad:
                names = ", ".join(f"{p} ({1000 * e:.0f} mm)" for p, e in bad)
                raise RuntimeError(f"the arm cannot reach: {names}; the base should stop closer")

        for phase, (x, y, z), gripper in phases:
            goal_handle.publish_feedback(PickPlace.Feedback(phase=phase))
            changed = gripper != self.gripper
            if changed:
                self.set_gripper(gripper)
            self.move_to(phase, x, y, z)
            if changed:                                   # the joints may already be there: let the jaws move
                time.sleep(s.get("gripper_settle", 0.5))
        if goal.mode == "pick":
            with self.lock:
                reading = self.arm_state[5]
            if not holding(reading, s):
                raise RuntimeError(f"missed {goal.object_name}: gripper closed to {reading:.1f} %")

    def move_to(self, phase, x, y, z):
        """Send one fingertip target and wait until the arm is there (or phase_timeout)."""
        s = self.settings
        sent = time.monotonic()
        target = PoseStamped()
        target.header.stamp, target.header.frame_id = self.get_clock().now().to_msg(), "base"
        target.pose.position.x, target.pose.position.y, target.pose.position.z = x, y, z
        target.pose.orientation.w = 1.0
        self.target_pub.publish(target)
        while True:
            time.sleep(0.05)
            with self.lock:
                command, when, state = self.last_command, self.command_time, self.arm_state
            waited = time.monotonic() - sent
            if when < sent:
                if waited > s.get("ik_reply_timeout", 1.0):
                    raise RuntimeError(f"{phase}: the IK node sent no command (target refused or node not running)")
                continue
            if arm_reached(state, command, s.get("joint_tolerance", 3.0)):
                return
            if waited > s["settle_time"]:
                # e.g. the fingers touch the floor or the block: carry on, the gripper check decides
                self.get_logger().warn(f"{phase}: arm not within {s.get('joint_tolerance', 3.0)} deg "
                                       f"after {s['settle_time']} s, going on")
                return

    def set_gripper(self, value):
        if not self.ik_params.wait_for_services(timeout_sec=2.0):
            raise RuntimeError("the Assignment 03 inverse_kinematics node is not running")
        future = self.ik_params.set_parameters([Parameter("gripper", value=float(value))])
        start = time.monotonic()
        while not future.done():
            if time.monotonic() - start > 2.0:
                raise RuntimeError("setting the gripper timed out")
            time.sleep(0.02)
        self.gripper = value


def main():
    rclpy.init()
    node = PickPlaceServer()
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
