"""Lens calibration of the robot's front (base) camera with the 10 x 7 inner-corner checkerboard, from the same
device and settings as the runtime camera node (MJPG, 640 x 480). Stop the robot stack first (it holds the camera).

Hold the board in front of the camera at different distances (0.3 to 1.5 m), in all parts of the picture, also
tilted; a picture is saved when the board is somewhere new. The 3 x 3 grid turns green with 2 boards per cell.
After TARGET pictures (or Q) it calibrates and writes an Assignment 04 style intrinsics file:

    python3 experiments/calibrate_front_camera.py [--out roomrunner/roomrunner_bringup/config/front_camera_intrinsics.yaml]

It also prints the old calibration next to the new one, so the change in focal length shows how far the marker
distances were off (a 10 % longer focal length makes every marker read 10 % further).
"""
import argparse
import time
from pathlib import Path

import cv2
import numpy as np
import yaml

DEVICE = "/dev/v4l/by-path/pci-0000:00:14.0-usb-0:3:1.0-video-index0"
OLD = "/home/team20/FOR26/ros_ws/src/aruco_localization/config/camera_intrinsics.yaml"
BOARD, SQUARE, TARGET = (10, 7), 0.025, 30          # inner corners; square size (m) does not change K


def open_camera(device):
    camera = cv2.VideoCapture(device, cv2.CAP_V4L2)
    camera.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    camera.set(cv2.CAP_PROP_FPS, 30)
    if not camera.isOpened():
        raise SystemExit(f"cannot open {device} (is the robot stack still running?)")
    return camera


def write(path, K, dist, rms, n, size):
    flat = lambda a: [float(v) for v in np.asarray(a).ravel()]
    data = {"camera_name": "lekiwi_front_camera", "image_width": size[0], "image_height": size[1],
            "camera_matrix": {"rows": 3, "cols": 3, "data": flat(K)},
            "distortion_model": "plumb_bob",
            "distortion_coefficients": {"rows": 1, "cols": 5, "data": flat(dist)},
            "rectification_matrix": {"rows": 3, "cols": 3, "data": flat(np.eye(3))},
            "projection_matrix": {"rows": 3, "cols": 4, "data": flat(np.hstack([K, np.zeros((3, 1))]))},
            "calibration": {"rms_reprojection_error_px": float(rms), "pictures_used": n,
                            "board_inner_corners": list(BOARD), "date": time.strftime("%Y-%m-%d %H:%M")}}
    Path(path).write_text(yaml.safe_dump(data, sort_keys=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--device", default=DEVICE)
    parser.add_argument("--out", default=str(Path(__file__).resolve().parents[1] /
                                             "roomrunner/roomrunner_bringup/config/front_camera_intrinsics.yaml"))
    args = parser.parse_args()
    folder = Path.home() / "roomrunner_data" / f"front_calibration_{time.strftime('%Y%m%d_%H%M')}"
    folder.mkdir(parents=True, exist_ok=True)
    camera = open_camera(args.device)
    grid = np.zeros((BOARD[0] * BOARD[1], 3), np.float32)
    grid[:, :2] = np.mgrid[0:BOARD[0], 0:BOARD[1]].T.reshape(-1, 2) * SQUARE
    saved, corners_all, size = [], [], None
    win = "front camera calibration (Q to finish)"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win, 960, 720)
    while len(saved) < TARGET:
        ok, frame = camera.read()
        if not ok:
            continue
        size = (frame.shape[1], frame.shape[0])
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        found, corners = cv2.findChessboardCorners(gray, BOARD, flags=cv2.CALIB_CB_ADAPTIVE_THRESH +
                                                   cv2.CALIB_CB_FAST_CHECK + cv2.CALIB_CB_NORMALIZE_IMAGE)
        view, status = frame.copy(), "no board"
        if found:
            corners = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1),
                                       (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001))
            c = corners.reshape(-1, 2)
            centre, extent = c.mean(axis=0), np.ptp(c, axis=0).max()
            new = all(np.hypot(*(centre - s[:2])) > 60 or abs(extent - s[2]) > 0.2 * s[2] for s in saved)
            cv2.drawChessboardCorners(view, BOARD, corners, found)
            if new:
                cv2.imwrite(str(folder / f"board_{len(saved):02d}.png"), frame)
                saved.append((centre[0], centre[1], extent))
                corners_all.append(corners)
                status = f"SAVED {len(saved)}/{TARGET}"
                print(status, flush=True)
            else:
                status = "found: move / tilt it somewhere new"
        h, w = frame.shape[:2]
        for gx in range(3):
            for gy in range(3):
                n = sum(1 for s in saved if int(s[0] * 3 / w) == gx and int(s[1] * 3 / h) == gy)
                colour = (0, 220, 0) if n >= 2 else (0, 140, 255)
                cv2.rectangle(view, (gx * w // 3 + 3, gy * h // 3 + 3), ((gx + 1) * w // 3 - 3, (gy + 1) * h // 3 - 3),
                              colour, 2)
                cv2.putText(view, str(n), (gx * w // 3 + 10, (gy + 1) * h // 3 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                            colour, 2)
        cv2.putText(view, f"{status}   {len(saved)}/{TARGET}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        cv2.imshow(win, view)
        if cv2.waitKey(30) & 0xFF == ord("q"):
            break
    camera.release()
    cv2.destroyAllWindows()
    if len(corners_all) < 10:
        raise SystemExit(f"only {len(corners_all)} pictures: need at least 10")
    # the saved pictures again with the accurate detector: the fast one's corners gave 4.6 px instead of 0.18
    corners_all = [c.astype(np.float32) for c in (cv2.findChessboardCornersSB(
        cv2.imread(str(f), cv2.IMREAD_GRAYSCALE), BOARD, flags=cv2.CALIB_CB_EXHAUSTIVE + cv2.CALIB_CB_ACCURACY)[1]
        for f in sorted(folder.glob("board_*.png"))) if c is not None]
    rms, K, dist, _, _ = cv2.calibrateCamera([grid] * len(corners_all), corners_all, size, None, None)
    write(args.out, K, dist, rms, len(corners_all), size)
    old = yaml.safe_load(open(OLD))
    K_old = np.array(old["camera_matrix"]["data"]).reshape(3, 3)
    print(f"\n{len(corners_all)} pictures, RMS {rms:.3f} px (old calibration: "
          f"{old.get('calibration', {}).get('rms_reprojection_error_px', float('nan')):.3f} px)")
    print(f"focal length fx {K[0, 0]:.1f} fy {K[1, 1]:.1f} px (old {K_old[0, 0]:.1f} {K_old[1, 1]:.1f}): "
          f"marker distances change by {100 * (K[0, 0] / K_old[0, 0] - 1):+.1f} %")
    print(f"centre cx {K[0, 2]:.1f} cy {K[1, 2]:.1f} (old {K_old[0, 2]:.1f} {K_old[1, 2]:.1f}); distortion "
          f"{np.round(dist.ravel(), 3)}")
    print(f"written: {args.out}   pictures: {folder}")


if __name__ == "__main__":
    main()
