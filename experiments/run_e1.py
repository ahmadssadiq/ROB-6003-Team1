"""Run experiment E1 (localization accuracy): drive the routes of e1_routes.yaml and log, at every checkpoint
and every 0.1 s, the ground truth, odometry alone and each localization estimate.

In the simulator (the stack running, no mission request):
    ros2 launch roomrunner_bringup sim.launch.py request:=none
    python experiments/run_e1.py --routes sim_loop sim_east --runs 3
On the real robot (robot.launch.py running, checkpoints taped on the floor):
    python experiments/run_e1.py --routes room_loop --runs 3 --truth tape

--truth sim:  ground truth from /true_pose (the simulator).
--truth tape: at every checkpoint the robot stops and you type the measured position of its base centre.
Estimators: odometry alone (re-zeroed at each run's start, e1.py) and --estimators name:topic pairs
(geometry_msgs/PoseStamped in the map frame); default pf:robot_pose (the wall-marker particle filter).
Writes experiments/data/e1_checkpoints.csv and e1_timeseries.csv (--append to add to them). Then:
    python3 experiments/analyze.py e1
"""
import argparse
import csv
import math
import time
from pathlib import Path

import rclpy
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Odometry
from rclpy.action import ActionClient

from e1 import CHECKPOINT_COLUMNS, TIMESERIES_COLUMNS, columns, load_routes, odom_anchor, odom_in_map
from roomrunner_interfaces.action import NavigateTo
from roomrunner_interfaces.srv import PlanPath

DATA = Path(__file__).resolve().parent / "data"


def yaw_of(q):
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))


def pose_of(msg):
    p = msg.pose.pose if isinstance(msg, Odometry) else msg.pose
    return p.position.x, p.position.y, yaw_of(p.orientation)


def stamped(x, y, yaw):
    msg = PoseStamped()
    msg.header.frame_id = "map"
    msg.pose.position.x, msg.pose.position.y = float(x), float(y)
    msg.pose.orientation.z, msg.pose.orientation.w = math.sin(yaw / 2), math.cos(yaw / 2)
    return msg


class E1Runner:
    def __init__(self, args):
        self.args = args
        self.estimators = [e.split(":") for e in args.estimators]
        self.node = rclpy.create_node("run_e1")
        self.last = {}
        n = self.node
        n.create_subscription(PoseStamped, "true_pose", lambda m: self.last.update(true=pose_of(m)), 10)
        n.create_subscription(Odometry, "odom", lambda m: self.last.update(odom=pose_of(m)), 10)
        for name, topic in self.estimators:
            n.create_subscription(PoseStamped, topic, lambda m, k=name: self.last.update({k: pose_of(m)}), 10)
        self.plan_client = n.create_client(PlanPath, "plan_path")
        self.nav_client = ActionClient(n, NavigateTo, "navigate_to")
        self.names = ["odom"] + [name for name, _ in self.estimators]
        mode = "a" if args.append else "w"
        DATA.mkdir(exist_ok=True)
        self.cp_file = open(DATA / "e1_checkpoints.csv", mode, newline="")
        self.ts_file = open(DATA / "e1_timeseries.csv", mode, newline="")
        self.cp = csv.writer(self.cp_file)
        self.ts = csv.writer(self.ts_file)
        if not args.append:
            self.cp.writerow(columns(CHECKPOINT_COLUMNS, self.names))
            self.ts.writerow(columns(TIMESERIES_COLUMNS, self.names))
        self.run = None                      # (route, run, start time, T_map_odom) while a run is recorded
        n.create_timer(0.1, self.log_timeseries)

    def spin(self, seconds):
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            rclpy.spin_once(self.node, timeout_sec=0.02)

    def wait(self, future, seconds):
        end = time.monotonic() + seconds
        while not future.done() and time.monotonic() < end:
            rclpy.spin_once(self.node, timeout_sec=0.05)
        return future.result() if future.done() else None

    def estimates(self):
        route, run, start, T = self.run
        values = {"odom": odom_in_map(T, self.last["odom"])}
        for name, _ in self.estimators:
            values[name] = self.last.get(name)
        return values

    def row(self, values):
        out = []
        for name in self.names:
            v = values.get(name)
            out += [round(c, 4) for c in v] if v else ["", "", ""]
        return out

    def log_timeseries(self):
        if self.run is None or "true" not in self.last or self.args.truth != "sim":
            return
        route, run, start, _ = self.run
        self.ts.writerow([route, run, round(time.monotonic() - start, 2), *[round(c, 4) for c in self.last["true"]],
                          *self.row(self.estimates())])

    def truth(self, label, point):
        """The ground truth (x, y, yaw): the simulator's, or a tape measurement (heading: the checkpoint's)."""
        if self.args.truth == "sim":
            return self.last["true"]
        text = input(f"  {label}: measured base centre 'x y' (m, map frame): ").split()
        return (float(text[0]), float(text[1]), point[2]) if len(text) >= 2 else tuple(point)

    def go_to(self, x, y, yaw):
        """Plan with A* from the robot's estimate and drive there. Returns a message or None when arrived."""
        robot = self.last.get(self.estimators[0][0])
        if robot is None:
            return "no robot pose"
        result = self.wait(self.plan_client.call_async(PlanPath.Request(start=stamped(*robot), goal=stamped(x, y, yaw))), 10)
        if result is None or not result.success:
            return f"no path ({result.message if result else 'plan_path timed out'})"
        goal = NavigateTo.Goal(path=result.path, position_tolerance=self.args.tolerance, yaw_tolerance=math.radians(6))
        handle = self.wait(self.nav_client.send_goal_async(goal), 10)
        if handle is None or not handle.accepted:
            return "navigate_to refused the goal"
        done = self.wait(handle.get_result_async(), self.args.timeout)
        if done is None:
            return "navigate_to timed out"
        return None if done.result.success else done.result.message

    def checkpoint(self, route, run, index, point):
        self.spin(self.args.settle)                       # stand still: the filter's last update is in
        true = self.truth(f"checkpoint {index}", point)
        values = self.estimates()
        self.cp.writerow([route, run, index, *[round(c, 4) for c in true], *self.row(values)])
        self.cp_file.flush()
        errors = "  ".join(f"{k} {100 * math.dist(true[:2], v[:2]):5.1f} cm" for k, v in values.items() if v)
        print(f"  checkpoint {index}: {errors}")

    def drive(self):
        routes = load_routes()
        if not self.plan_client.wait_for_service(timeout_sec=10) or not self.nav_client.wait_for_server(timeout_sec=10):
            raise SystemExit("plan_path / navigate_to not found: launch the stack first (request:=none).")
        self.spin(1.0)
        for route in self.args.routes:
            points = routes[route]
            for run in range(1, self.args.runs + 1):
                print(f"{route} run {run}: to the start")
                problem = self.go_to(*points[0])
                if problem:
                    print(f"  could not reach the start: {problem}; skipping this run")
                    continue
                self.spin(self.args.settle)
                true = self.truth("start", points[0])
                self.run = (route, run, time.monotonic(), odom_anchor(true, self.last["odom"]))
                self.checkpoint(route, run, 0, points[0])
                for index, point in enumerate(points[1:], 1):
                    problem = self.go_to(*point)
                    if problem:
                        print(f"  checkpoint {index} not reached: {problem}")
                        break
                    self.checkpoint(route, run, index, point)
                self.run = None
                self.ts_file.flush()
        self.cp_file.close()
        self.ts_file.close()
        print(f"Wrote {DATA / 'e1_checkpoints.csv'} and e1_timeseries.csv. Plot: python3 experiments/analyze.py e1")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--routes", nargs="+", default=["sim_loop", "sim_east"])
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--truth", choices=["sim", "tape"], default="sim")
    parser.add_argument("--estimators", nargs="+", default=["pf:robot_pose"], help="name:topic (PoseStamped, map)")
    parser.add_argument("--tolerance", type=float, default=0.05, help="m: stop this close (by the estimate)")
    parser.add_argument("--settle", type=float, default=1.5, help="s to stand still before reading a checkpoint")
    parser.add_argument("--timeout", type=float, default=180.0, help="s per leg")
    parser.add_argument("--append", action="store_true")
    rclpy.init()
    E1Runner(parser.parse_args()).drive()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
