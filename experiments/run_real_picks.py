"""Real robot: pick each cube and come back to home, one try per colour (no tray).

Start the robot stack first (robot.launch.py arm:=act planner:=llmp, the overhead node, map_fusion and the
path planner on room_map), the robot on the home mark facing wall marker 2. Then, in a terminal with ROS sourced:

    python3 experiments/run_real_picks.py                       # yellow, violet, red
    python3 experiments/run_real_picks.py --colours violet      # one colour

Before each try it waits for Enter (take the last cube out of the gripper first). For each try it logs the
mission states, the result, the time and the robot track (/robot_pose) to ~/roomrunner_data/real_picks/.
"""
import argparse
import csv
import math
import time
from pathlib import Path

import rclpy
from geometry_msgs.msg import PoseStamped
from rclpy.node import Node
from std_msgs.msg import String

from roomrunner_interfaces.msg import MissionStatus

OUT = Path.home() / "roomrunner_data" / "real_picks"


class Runner(Node):
    def __init__(self):
        super().__init__("run_real_picks")
        self.request_pub = self.create_publisher(String, "task_request", 10)
        self.create_subscription(MissionStatus, "mission_status", self.on_status, 10)
        self.create_subscription(PoseStamped, "robot_pose", self.on_pose, 10)
        self.body = None
        self.create_subscription(PoseStamped, "overhead_robot_body", self.on_body, 10)
        self.state, self.detail, self.track, self.events = "", "", [], []

    def on_status(self, msg):
        if (msg.state, msg.detail) != (self.state, self.detail):
            self.state, self.detail = msg.state, msg.detail
            self.events.append((time.time(), msg.state, msg.detail))
            print(f"  {time.strftime('%H:%M:%S')} [{msg.state}] {msg.detail}", flush=True)

    def on_pose(self, msg):
        q = msg.pose.orientation
        yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
        self.track.append((time.time(), msg.pose.position.x, msg.pose.position.y, yaw))

    def on_body(self, msg):
        self.body = (msg.pose.position.x, msg.pose.position.y)

    def preflight(self, limit=0.15, wait=40.0):
        """The overhead camera must see the robot's body near where the robot thinks it is (after the re-seed).
        Returns (ok, message)."""
        end = time.time() + wait
        while time.time() < end:
            self.spin_for(1.0)
            if self.body and self.track:
                off = math.hypot(self.body[0] - self.track[-1][1], self.body[1] - self.track[-1][2])
                if off <= limit:
                    return True, f"robot pose agrees with the overhead camera ({100 * off:.0f} cm)"
        if not self.body:
            return False, "the overhead camera does not see the robot's body (is overhead.launch.py running?)"
        if not self.track:
            return False, "no robot_pose"
        off = math.hypot(self.body[0] - self.track[-1][1], self.body[1] - self.track[-1][2])
        return False, (f"the robot thinks it is at ({self.track[-1][1]:.2f}, {self.track[-1][2]:.2f}) but the "
                       f"overhead camera sees it at ({self.body[0]:.2f}, {self.body[1]:.2f}): {100 * off:.0f} cm off")

    def spin_for(self, seconds):
        end = time.time() + seconds
        while time.time() < end:
            rclpy.spin_once(self, timeout_sec=0.05)

    def run(self, colour, timeout):
        self.track, self.events, self.state = [], [], ""
        request = f"Pick up the {colour} cuboid, then come back to home."
        while self.request_pub.get_subscription_count() == 0:
            self.spin_for(0.5)
        start = time.time()
        self.request_pub.publish(String(data=request))
        print(f"\nsent: {request}", flush=True)
        while time.time() - start < timeout:
            self.spin_for(0.2)
            if self.state in ("DONE", "FAILED") and time.time() - start > 3:
                break
        return request, self.state or "TIMEOUT", self.detail, time.time() - start


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--colours", nargs="+", default=["yellow", "violet", "red"])
    parser.add_argument("--timeout", type=float, default=300.0, help="s per try")
    parser.add_argument("--pause", type=float, default=0.0,
                        help="s to wait before each try instead of waiting for Enter (0: wait for Enter)")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    rclpy.init()
    node = Runner()
    node.spin_for(2.0)
    rows = []
    try:
        for colour in args.colours:
            if args.pause > 0:
                print(f"\n{colour} try starts in {args.pause:.0f} s: take the last cube out of the gripper.", flush=True)
                node.spin_for(args.pause)
            else:
                input(f"\n{colour} try: robot on the home mark, gripper empty, {colour} cube in the phone's view. "
                      "Press Enter to start (Ctrl+C to stop)...")
            ok, message = node.preflight()
            print(f"pre-flight: {message}", flush=True)
            if not ok:
                print("NOT STARTED: put the robot where it thinks it is (or restart with reseed:=true).", flush=True)
                break
            node.track = node.track[-1:]
            request, result, detail, seconds = node.run(colour, args.timeout)
            end = node.track[-1] if node.track else (0, float("nan"), float("nan"), float("nan"))
            home_error = 100 * math.hypot(end[1] - 2.146, end[2] - 0.82)   # home: under floor tag 32
            rows.append((colour, result, detail, round(seconds, 1), round(end[1], 3), round(end[2], 3),
                         round(math.degrees(end[3]), 1), round(home_error, 1)))
            print(f"=> {colour}: {result} in {seconds:.0f} s, ended {home_error:.1f} cm from home", flush=True)
            with open(OUT / f"track_{stamp}_{colour}.csv", "w", newline="") as f:
                csv.writer(f).writerows([("t", "x", "y", "yaw")] + node.track)
            with open(OUT / f"events_{stamp}_{colour}.csv", "w", newline="") as f:
                csv.writer(f).writerows([("t", "state", "detail")] + node.events)
    except KeyboardInterrupt:
        print("\nstopped")
    with open(OUT / f"summary_{stamp}.csv", "w", newline="") as f:
        csv.writer(f).writerows([("colour", "result", "detail", "seconds", "end_x", "end_y", "end_yaw_deg",
                                  "end_to_home_cm")] + rows)
    print("\nSummary:")
    for r in rows:
        print(f"  {r[0]:7s} {r[1]:7s} {r[3]:6.0f} s, {r[7]:.1f} cm from home  ({r[2]})")
    print(f"Logs: {OUT}")
    node.destroy_node()
    rclpy.try_shutdown()


if __name__ == "__main__":
    main()
