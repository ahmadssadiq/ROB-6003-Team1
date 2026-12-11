"""Talk to RoomRunner from a terminal: type a request, see the LLM's plan and follow the mission until it ends.

    python3 experiments/ask_robot.py          # with the robot stack running (ROS sourced, domain 20)
    python3 experiments/ask_robot.py "Go to the violet cuboid, pick it up and come back home."   # send it first

Each request goes to /task_request (task parser: LLM -> PDDL -> plan). The plan (/task_spec) and every mission
state (/mission_status) are printed as they come, until DONE or FAILED; then it asks for the next request.
Ctrl+C during a mission stops following it (the robot carries on); Ctrl+C at the prompt (or "quit") exits.
Everything shown is also written to ~/roomrunner_data/ask_robot_<time>.log.
"""
import math
import readline  # noqa: F401  (arrow keys and history for input())
import threading
import time
from pathlib import Path

import rclpy
from geometry_msgs.msg import PoseStamped
from rclpy.node import Node
from std_msgs.msg import String

from roomrunner_interfaces.msg import MissionStatus, TaskSpec

BOLD, DIM, GREEN, RED, YELLOW, BLUE, END = "\033[1m", "\033[2m", "\033[32m", "\033[31m", "\033[33m", "\033[34m", "\033[0m"
COLOURS = {"DONE": GREEN, "FAILED": RED, "RETRY": YELLOW, "PICK": BLUE, "PLACE": BLUE}
EXAMPLES = ["Go to the violet cuboid, pick it up and come back home.",
            "Pick up the red cuboid, then come back to home.",
            "Go home."]


class Robot(Node):
    def __init__(self, log):
        super().__init__("ask_robot")
        self.log, self.lock = log, threading.Lock()
        self.status, self.spec, self.pose, self.status_time = None, None, None, 0.0
        self.events = []
        self.request_pub = self.create_publisher(String, "task_request", 10)
        self.create_subscription(MissionStatus, "mission_status", self.on_status, 10)
        self.create_subscription(TaskSpec, "task_spec", self.on_spec, 10)
        self.create_subscription(PoseStamped, "robot_pose", self.on_pose, 10)

    def on_status(self, msg):
        with self.lock:
            self.status_time = time.time()
            if self.status != (msg.state, msg.detail):
                self.status = (msg.state, msg.detail)
                self.events.append(("status", msg.state, msg.detail))

    def on_spec(self, msg):
        with self.lock:
            self.events.append(("plan", msg))

    def on_pose(self, msg):
        q = msg.pose.orientation
        self.pose = (msg.pose.position.x, msg.pose.position.y,
                     math.degrees(math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))))

    def take_events(self):
        with self.lock:
            events, self.events = self.events, []
        return events


def say(log, text, colour=""):
    print(f"{colour}{text}{END if colour else ''}", flush=True)
    log.write(text + "\n")
    log.flush()


def follow(robot, log, request, timeout=900.0):
    """Print the plan and the mission states for one request until DONE/FAILED (or Ctrl+C)."""
    start, seen_start = time.time(), False
    robot.take_events()
    robot.request_pub.publish(String(data=request))
    say(log, f"{DIM}sent at {time.strftime('%H:%M:%S')}, the LLM is planning...{END}")
    while time.time() - start < timeout:
        time.sleep(0.1)
        for event in robot.take_events():
            if event[0] == "plan":
                spec = event[1]
                if spec.steps:
                    steps = "  ->  ".join(f"{s.skill}({s.target})" for s in spec.steps)
                    say(log, f"plan ({spec.planner}, {spec.replans} re-plans):  {steps}", BOLD)
                else:
                    say(log, f"no valid plan for this request ({spec.planner}, {spec.replans} re-plans)", RED)
                    return
                continue
            _, state, detail = event
            if state == "PARSE_TASK":
                seen_start = True
            if not seen_start:
                continue
            say(log, f"  {time.strftime('%H:%M:%S')}  {state:15s} {detail}", COLOURS.get(state, ""))
            if state in ("DONE", "FAILED"):
                if robot.pose:
                    say(log, f"  robot at x {robot.pose[0]:.2f} m, y {robot.pose[1]:.2f} m, {robot.pose[2]:.0f} deg; "
                             f"{time.time() - start:.0f} s", DIM)
                return
    say(log, "no end of the mission within the time limit", YELLOW)


def main():
    import sys
    first = " ".join(sys.argv[1:]).strip()
    path = Path.home() / "roomrunner_data" / f"ask_robot_{time.strftime('%Y%m%d_%H%M%S')}.log"
    log = open(path, "w")
    rclpy.init()
    robot = Robot(log)
    def spin():
        try:
            rclpy.spin(robot)
        except Exception:                        # the executor stops when we shut down: nothing to report
            pass
    threading.Thread(target=spin, daemon=True).start()
    print(f"\n{BOLD}RoomRunner{END}  type a request (or a number for an example); Ctrl+C or 'quit' to exit")
    for i, example in enumerate(EXAMPLES, start=1):
        print(f"  {DIM}{i}{END}  {example}")
    end = time.time() + 6.0                      # ROS discovery takes a few seconds
    while time.time() < end and time.time() - robot.status_time > 3:
        time.sleep(0.2)
    if time.time() - robot.status_time > 3:
        print(f"{YELLOW}no mission_status yet: is the robot stack running?{END}")
    try:
        while True:
            if first:
                text, first = first, ""
                print(f"\n{BOLD}> {END}{text}")
            else:
                text = input(f"\n{BOLD}> {END}").strip()
            if not text:
                continue
            if text.lower() in ("quit", "exit", "q"):
                break
            if text.isdigit() and 1 <= int(text) <= len(EXAMPLES):
                text = EXAMPLES[int(text) - 1]
                print(f"  {text}")
            if robot.request_pub.get_subscription_count() == 0:
                print(f"{RED}no task parser is listening: start the robot stack first{END}")
                continue
            log.write(f"\n> {text}\n")
            try:
                follow(robot, log, text)
            except KeyboardInterrupt:
                say(log, "\n(stopped following; the robot carries on)", YELLOW)
    except (KeyboardInterrupt, EOFError):
        print()
    print(f"log: {path}")
    log.close()
    robot.destroy_node()
    rclpy.try_shutdown()


if __name__ == "__main__":
    main()
