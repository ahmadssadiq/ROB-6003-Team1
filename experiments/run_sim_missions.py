"""Run a list of missions in the simulator and measure each one, for the report.

Start the simulator without a request first (conda environment), then this (system Python with ROS sourced):
    ros2 launch roomrunner_bringup sim.launch.py request:=none
    python3 experiments/run_sim_missions.py                     # the 7 missions below
    python3 experiments/run_sim_missions.py --requests "go to the tray" "go home"

For every mission: the result (DONE or FAILED and why), seconds, retries, the worst localization error
(/robot_pose, the filter's estimate, against the simulator's /true_pose) at the stops, and how far from the
object the robot really stopped (the mission aims for robot.yaml reach.standoff, 0.24 m). The objects the
robot uses come only from the overhead camera (overhead_node on the simulated camera's pictures); the true
object positions of sim_room.yaml are used here only to score the stops.
Writes experiments/data/sim_missions.csv.
"""
import argparse
import csv
import math
import time
from pathlib import Path

import rclpy
import yaml
from geometry_msgs.msg import PoseStamped
from rclpy.node import Node
from std_msgs.msg import String

from roomrunner_interfaces.msg import MissionStatus

ROOT = Path(__file__).resolve().parents[1]
ROOM = ROOT / "roomrunner" / "roomrunner_sim" / "config" / "sim_room.yaml"
REQUESTS = ["bring the violet cuboid to the tray then go home", "go to the violet cuboid", "go to the tray",
            "bring the violet cuboid to the tray", "bring the blue cuboid to the tray then go home",
            "bring the red cuboid to the tray then go home", "go home"]


class Missions(Node):
    def __init__(self, targets):
        super().__init__("run_sim_missions")
        self.targets = targets
        self.request_pub = self.create_publisher(String, "task_request", 10)
        self.create_subscription(MissionStatus, "mission_status", self.on_status, 10)
        self.create_subscription(PoseStamped, "robot_pose", lambda m: setattr(self, "estimate", m.pose), 10)
        self.create_subscription(PoseStamped, "true_pose", lambda m: setattr(self, "true", m.pose), 10)
        self.estimate = self.true = None
        self.state, self.detail, self.stops, self.retries = None, "", [], 0

    def on_status(self, msg):
        if msg.state != self.state:
            if msg.state == "RETRY":
                self.retries += 1
            if msg.state in ("PICK", "PLACE", "DONE") and self.estimate and self.true:
                error = math.hypot(self.estimate.position.x - self.true.position.x,
                                   self.estimate.position.y - self.true.position.y)
                target = next((t for t in self.targets if t in msg.detail), None)
                distance = (math.hypot(self.true.position.x - self.targets[target][0],
                                       self.true.position.y - self.targets[target][1]) if target else None)
                self.stops.append((target, error, distance))
        self.state, self.detail = msg.state, msg.detail

    def spin_for(self, seconds):
        end = time.time() + seconds
        while time.time() < end:
            rclpy.spin_once(self, timeout_sec=0.1)

    def run(self, request, timeout):
        self.stops, self.retries = [], 0
        while self.request_pub.get_subscription_count() == 0:       # wait until task_parser listens
            rclpy.spin_once(self, timeout_sec=0.1)
        self.spin_for(1.0)
        start = sent = time.time()
        self.state = "SENT"
        self.request_pub.publish(String(data=request))
        while self.state not in ("DONE", "FAILED") or time.time() - start < 2:
            rclpy.spin_once(self, timeout_sec=0.1)
            if self.state in ("SENT", "IDLE") and time.time() - sent > 8:    # not picked up: send again
                self.request_pub.publish(String(data=request))
                sent = time.time()
            if time.time() - start > timeout:
                self.state, self.detail = "TIMEOUT", f"{timeout} s"
                break
        return time.time() - start


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--requests", nargs="+", default=REQUESTS)
    parser.add_argument("--timeout", type=float, default=300.0)
    parser.add_argument("--out", default=str(ROOT / "experiments" / "data" / "sim_missions.csv"))
    args = parser.parse_args()
    room = yaml.safe_load(ROOM.read_text())
    targets = {name: pose[:2] for name, pose in room["cuboids"].items()}
    targets["tray"] = room["tray"]["position"]

    rclpy.init()
    node = Missions(targets)
    rows = []
    for request in args.requests:
        seconds = node.run(request, args.timeout)
        worst = max((s[1] for s in node.stops), default=float("nan"))
        stops = "; ".join(f"{t} {100 * d:.1f} cm" for t, _, d in node.stops if t and d is not None)
        rows.append({"request": request, "result": node.state, "seconds": round(seconds, 1), "retries": node.retries,
                     "worst_localization_error_cm": round(100 * worst, 1), "stop_distance": stops,
                     "detail": node.detail})
        print(f"{request!r}: {node.state} in {seconds:.0f} s, {node.retries} retries, worst localization error "
              f"{100 * worst:.1f} cm, stops: {stops}", flush=True)
    node.destroy_node()
    rclpy.shutdown()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    done = sum(r["result"] == "DONE" for r in rows)
    print(f"{done} of {len(rows)} missions DONE; written to {args.out}")


if __name__ == "__main__":
    main()
