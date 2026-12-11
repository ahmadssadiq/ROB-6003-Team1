"""Replay a recorded run into the live viewer and save it as a video, without a window.

    python3 experiments/replay_view.py ~/roomrunner_data/real_picks/run_20261210_door --rate 2 --domain 71

Plays <run>/bag with `ros2 bag play` on its own ROS domain (so a running robot is not disturbed), draws the
same view as live_view.py and writes <run>/live_view_replay.mp4 at --fps frames per second of run time:
frames are placed by bag time, so the video plays in real time whatever --rate is. Stops when the bag ends.
"""
import argparse
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import cv2
import yaml


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run", help="run folder with a bag/ inside")
    parser.add_argument("--rate", type=float, default=2.0, help="bag play rate")
    parser.add_argument("--fps", type=float, default=10.0, help="video frames per second of run time")
    parser.add_argument("--domain", default="71", help="ROS_DOMAIN_ID for the replay")
    parser.add_argument("--grid", default="room_map")
    args = parser.parse_args()
    os.environ["ROS_DOMAIN_ID"] = args.domain          # before rclpy starts
    os.environ["ROS_AUTOMATIC_DISCOVERY_RANGE"] = "LOCALHOST"
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import rclpy
    import live_view

    run = Path(args.run).expanduser()
    meta = yaml.safe_load(open(run / "bag/metadata.yaml"))["rosbag2_bagfile_information"]
    start = meta["starting_time"]["nanoseconds_since_epoch"] / 1e9
    length = meta["duration"]["nanoseconds"] / 1e9
    rclpy.init()
    node = live_view.Viewer(argparse.Namespace(grid=args.grid, radius=0.22, comfort=0.15, standoff=0.24, record=""))
    threading.Thread(target=rclpy.spin, args=(node,), daemon=True).start()
    time.sleep(2)
    play = subprocess.Popen(["ros2", "bag", "play", str(run / "bag"), "-r", str(args.rate)],
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    t0, written, writer = time.time(), 0, None
    out = run / "live_view_replay.mp4"
    while play.poll() is None:
        image = node.frame()
        bag_t = (time.time() - t0) * args.rate
        stamp = time.strftime("%H:%M:%S", time.localtime(start + bag_t))
        cv2.putText(image, f"{stamp}  replay", (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
        if writer is None:
            writer = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), args.fps, (image.shape[1], image.shape[0]))
        while written < int(bag_t * args.fps):
            writer.write(image)
            written += 1
        time.sleep(0.5 / (args.fps * args.rate))
    writer.release()
    node.destroy_node()
    rclpy.try_shutdown()
    print(f"{out}: {written / args.fps:.0f} s of {length:.0f} s run")


if __name__ == "__main__":
    main()
