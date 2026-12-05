"""Record a simulator run as a video and a pose log, for the report and the presentation.

Start the simulator with the chase camera on, then this (both in the conda environment):
    ros2 launch roomrunner_bringup sim.launch.py chase_rate:=10
    python experiments/record_sim.py --name mission

Writes ~/roomrunner_data/sim_runs/<name>.mp4 (left: a camera following the robot; right: the overhead camera
with the robot's true path in green and its own estimate, the wall-marker particle filter, in blue) and
<name>.csv (t, true x y yaw, estimated x y yaw, mission state). Stops when the mission ends (DONE or FAILED),
when a trajectory_follower run ends, or after --duration s. Plot: python3 experiments/analyze.py localization <name>
"""
import argparse
import csv
import math
import sys
import time
from pathlib import Path

import av
import cv2
import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped
from sensor_msgs.msg import Image
from std_msgs.msg import Float64MultiArray

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "roomrunner" / p) for p in ("roomrunner_sim", "roomrunner_perception")]
from roomrunner_perception.overhead_camera import OverheadCamera  # noqa: E402
from roomrunner_sim.sim_config import load_room, overhead_model  # noqa: E402
from roomrunner_interfaces.msg import MissionStatus  # noqa: E402

GREEN, BLUE, WHITE = (0, 190, 0), (255, 110, 30), (255, 255, 255)


def yaw_of(q):
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))


def to_bgr(msg):
    frame = np.frombuffer(msg.data, np.uint8).reshape(msg.height, msg.width, 3)
    return cv2.cvtColor(frame, cv2.COLOR_RGB2BGR) if msg.encoding == "rgb8" else frame.copy()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--name", default=time.strftime("run_%H%M%S"))
    parser.add_argument("--duration", type=float, default=600.0)
    parser.add_argument("--out-dir", default="~/roomrunner_data/sim_runs")
    args = parser.parse_args()
    out = Path(args.out_dir).expanduser()
    out.mkdir(parents=True, exist_ok=True)

    K, rvec, tvec = overhead_model(load_room())
    camera = OverheadCamera(K=K, rvec=rvec, tvec=tvec)
    rclpy.init()
    node = rclpy.create_node("record_sim")
    last = {"state": "", "detail": "", "overhead": None, "tracking": None}
    node.create_subscription(PoseStamped, "true_pose", lambda m: last.update(true=(m.pose.position.x, m.pose.position.y, yaw_of(m.pose.orientation))), 10)
    node.create_subscription(PoseStamped, "robot_pose", lambda m: last.update(est=(m.pose.position.x, m.pose.position.y, yaw_of(m.pose.orientation))), 10)
    node.create_subscription(MissionStatus, "mission_status", lambda m: last.update(state=m.state, detail=m.detail), 10)
    node.create_subscription(Image, "overhead/image", lambda m: last.update(overhead=to_bgr(m)), 2)
    node.create_subscription(Float64MultiArray, "tracking_error", lambda m: last.update(tracking=time.monotonic()), 10)

    # H.264 baseline with the index at the front (faststart): plays in browsers and in-app viewers, which
    # showed the default (high profile, index at the end) as a black video
    container = av.open(str(out / f"{args.name}.mp4"), "w", options={"movflags": "+faststart"})
    stream = container.add_stream("libx264", rate=10, options={"profile": "baseline", "level": "3.1"})
    stream.width, stream.height, stream.pix_fmt = 1280, 480, "yuv420p"
    log = open(out / f"{args.name}.csv", "w", newline="")
    writer = csv.writer(log)
    writer.writerow(["t", "true_x", "true_y", "true_yaw", "est_x", "est_y", "est_yaw", "state"])
    trail_true, trail_est, start, ended = [], [], time.monotonic(), None

    def on_chase(msg):
        nonlocal ended
        t = time.monotonic() - start
        if "true" in last:
            trail_true.append(last["true"][:2])
        if "est" in last:
            trail_est.append(last["est"][:2])
        overhead = last["overhead"].copy() if last["overhead"] is not None else np.zeros((960, 1280, 3), np.uint8)
        for trail, colour in ((trail_true, GREEN), (trail_est, BLUE)):
            if len(trail) > 1:
                cv2.polylines(overhead, [np.array([camera.to_pixel(p) for p in trail], np.int32)], False, colour, 4)
        right = cv2.resize(overhead, (640, 480))
        left = to_bgr(msg)
        error = math.dist(last["true"][:2], last["est"][:2]) if "true" in last and "est" in last else float("nan")
        cv2.putText(left, f"{t:5.1f} s  {last['state']}", (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, WHITE, 2)
        cv2.putText(left, last["detail"][:48], (10, 56), cv2.FONT_HERSHEY_SIMPLEX, 0.55, WHITE, 1)
        cv2.putText(right, f"localization error {100 * error:4.1f} cm", (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, WHITE, 2)
        cv2.putText(right, "green: true path   blue: wall-marker estimate", (10, 465), cv2.FONT_HERSHEY_SIMPLEX, 0.55, WHITE, 1)
        frame = av.VideoFrame.from_ndarray(cv2.cvtColor(np.hstack([left, right]), cv2.COLOR_BGR2RGB), format="rgb24")
        for packet in stream.encode(frame):
            container.mux(packet)
        if "true" in last and "est" in last:
            writer.writerow([round(t, 2), *[round(v, 4) for v in last["true"]], *[round(v, 4) for v in last["est"]], last["state"]])
        follower_done = last["tracking"] is not None and time.monotonic() - last["tracking"] > 3.0
        if ended is None and (last["state"] in ("DONE", "FAILED") or follower_done):
            ended = time.monotonic()

    node.create_subscription(Image, "chase/image", on_chase, 2)
    print(f"Recording to {out / args.name}.mp4 (Ctrl+C to stop)")
    try:
        while time.monotonic() - start < args.duration and (ended is None or time.monotonic() - ended < 3.0):
            rclpy.spin_once(node, timeout_sec=0.05)
    except KeyboardInterrupt:
        pass
    for packet in stream.encode():
        container.mux(packet)
    container.close()
    log.close()
    print(f"wrote {out / args.name}.mp4 and .csv ({time.monotonic() - start:.0f} s, final state {last['state']})")


if __name__ == "__main__":
    main()
