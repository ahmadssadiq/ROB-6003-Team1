"""Calibrate the wrist camera's floor view (arm folded, travel pose) for the final alignment before a pick.

The robot stands still with the arm folded (robot.launch.py running). Put the red cuboid at each position the
window asks for (measured from the front edge of the base along the robot's centre line, and left/right of
that line); the picture is taken by itself once the cuboid has been still for 2 s. Then the homography (wrist
pixel -> base-frame floor point) is fitted and written into wrist_align.yaml. Q stops.

    ros2 run roomrunner_perception calibrate_wrist --ros-args -p settings_file:=<.../config/wrist_align.yaml>
"""
import re
import threading
import time

import cv2
import numpy as np
import rclpy
import yaml
from rclpy.node import Node
from sensor_msgs.msg import Image

from roomrunner_perception.wrist_align import find_blob, fit_homography

FRONT_EDGE = 0.105                     # m: base centre to the front edge (manipulation.yaml)
POSITIONS = [(0.19, 0.0), (0.26, 0.0), (0.19, 0.08), (0.19, -0.08), (0.26, 0.08), (0.26, -0.08),
             (0.225, 0.04), (0.225, -0.04)]   # base frame (m): inside ACT's trained area


def write_settings(path, H, error):
    text = open(path).read()
    rows = "[" + ", ".join("[" + ", ".join(f"{v:.8g}" for v in row) + "]" for row in H) + "]"
    text = re.sub(r"^homography:.*?(#.*)?$", lambda m: f"homography: {rows}   {m.group(1) or ''}".rstrip(),
                  text, count=1, flags=re.M)
    text = re.sub(r"^fit_error:.*?(#.*)?$", lambda m: f"fit_error: {error:.4f}   {m.group(1) or ''}".rstrip(),
                  text, count=1, flags=re.M)
    open(path, "w").write(text)


def main():
    rclpy.init()
    node = Node("calibrate_wrist")
    node.declare_parameter("settings_file", "")
    path = node.get_parameter("settings_file").value
    cfg = yaml.safe_load(open(path))
    low, high = cfg["colours"]["red_cuboid"]
    latest = {}
    node.create_subscription(Image, "wrist_camera/image", lambda m: latest.__setitem__("msg", m), 2)
    threading.Thread(target=rclpy.spin, args=(node,), daemon=True).start()
    pixels, history, win = [], [], "wrist calibration: red cuboid (Q to stop)"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    while len(pixels) < len(POSITIONS):
        x, y = POSITIONS[len(pixels)]
        msg = latest.get("msg")
        if msg is None:
            cv2.waitKey(200)
            continue
        image = np.frombuffer(msg.data, np.uint8).reshape(msg.height, msg.width, -1).copy()
        blob = find_blob(image, low, high, cfg.get("min_area", 300))
        now = time.monotonic()
        history = [(t, b) for t, b in history if now - t < 2.0] + ([(now, blob)] if blob else [])
        still = (blob is not None and len(history) > 8 and now - history[0][0] > 1.8
                 and max(np.hypot(b[0] - blob[0], b[1] - blob[1]) for _, b in history) < 3.0
                 and all(np.hypot(p[0] - blob[0], p[1] - blob[1]) > 30 for p in pixels))
        if still:
            pixels.append(blob[:2])
            print(f"P{len(pixels)}: base ({x:.3f}, {y:+.3f}) m <- pixel ({blob[0]:.0f}, {blob[1]:.0f})", flush=True)
            history = []
        for p in pixels:
            cv2.circle(image, (int(p[0]), int(p[1])), 6, (0, 255, 0), -1)
        if blob:
            cv2.circle(image, (int(blob[0]), int(blob[1])), 12, (0, 255, 255), 2)
        if len(pixels) < len(POSITIONS):
            x, y = POSITIONS[len(pixels)]
            side = f", {100 * abs(y):.0f} cm {'left' if y > 0 else 'right'}" if y else ", on the centre line"
            text = f"P{len(pixels) + 1}: {100 * (x - FRONT_EDGE):.1f} cm ahead of the front edge{side}"
            cv2.putText(image, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        cv2.imshow(win, image)
        if cv2.waitKey(100) & 0xFF == ord("q"):
            break
    cv2.destroyAllWindows()
    if len(pixels) >= 4:
        H, error = fit_homography(pixels, POSITIONS[:len(pixels)])
        write_settings(path, H.tolist(), error)
        print(f"homography from {len(pixels)} points, RMS error {100 * error:.1f} cm, written to {path}")
    else:
        print("fewer than 4 points: nothing written")
    node.destroy_node()
    rclpy.try_shutdown()


if __name__ == "__main__":
    main()
