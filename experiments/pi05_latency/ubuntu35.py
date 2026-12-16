"""Ubuntu SO-101 client. Shadow mode never writes goal positions."""

import argparse
import base64
import json
import re
import subprocess
import time
import threading
import tempfile
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, ExitStack
from pathlib import Path
import cv2
import numpy as np

JOINTS = [
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
]
TASKS = {
    "red": "Stack the red cube on top of the yellow cube.",
    "yellow": "Stack the yellow cube on top of the red cube.",
}
READY = b"READY pi05-26803835/step-035000 bounded3"
FPS = 30


def vector(x):
    a = np.asarray(x, dtype=float)
    if a.shape != (6,) or not np.isfinite(a).all():
        raise ValueError("Expected six finite joint values")
    return a


def envelope(cfg):
    lo, hi, delta = [vector(cfg[k]) for k in ("min", "max", "max_change_per_tick")]
    if (
        np.any(lo >= hi)
        or np.any(delta <= 0)
        or np.any(delta >= hi - lo)
        or lo[-1] < 0
        or hi[-1] > 100
    ):
        raise ValueError("Check the local arm limits")
    return lo, hi, delta


def command(plan, age, state, prior, limits):
    if not 0 <= age < 50 / FPS:
        raise TimeoutError("Expired action chunk")
    lo, hi, delta = limits
    if np.any(state < lo) or np.any(state > hi):
        raise ValueError("Arm outside local envelope")
    target = vector(plan[int(age * FPS)])
    lower = np.maximum.reduce([lo, state - delta, prior - delta])
    upper = np.minimum.reduce([hi, state + delta, prior + delta])
    if np.any(lower > upper):
        raise ValueError("Tracking error exceeds limit")
    return np.clip(target, lower, upper)


def packet(images, state, task):
    frames = []
    for frame in images:
        if frame.shape != (480, 640, 3):
            raise ValueError("Expected 640x480 BGR")
        ok, data = cv2.imencode(
            ".jpg",
            cv2.resize(frame, (224, 224), interpolation=cv2.INTER_AREA),
            [cv2.IMWRITE_JPEG_QUALITY, 85],
        )
        if not ok:
            raise ValueError("Camera encoding failed")
        frames.append(base64.b64encode(data).decode())
    return (
        b"TRIPLE "
        + json.dumps(
            [frames, vector(state).tolist(), TASKS[task]], allow_nan=False
        ).encode()
        + b"\n"
    )


def request(proc, msg):
    proc.stdin.write(msg)
    proc.stdin.flush()
    line = proc.stdout.readline(65536)
    if not line.startswith(b"RESULT "):
        raise RuntimeError("Torch inference failed")
    data = json.loads(line[7:])
    plan = np.asarray(data["actions"], dtype=float)
    if plan.shape != (50, 6) or not np.isfinite(plan).all():
        raise ValueError("Invalid plan")
    return plan, float(data["ms"])


@contextmanager
def connect(netid):
    if not re.fullmatch("[a-z]+[0-9]+", netid):
        raise ValueError("Invalid NetID")
    proc = subprocess.Popen(
        [
            "ssh",
            "-T",
            "-o",
            "StrictHostKeyChecking=yes",
            "-o",
            "ServerAliveInterval=15",
            "-o",
            "ServerAliveCountMax=3",
            netid + "@login.torch.hpc.nyu.edu",
            "bash /scratch/$USER/roomrunner_latency/vla/torch_vla.sh serve",
        ],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
    )
    try:
        for line in proc.stdout:
            if line.strip() == READY:
                break
            print(line.decode(errors="replace").strip(), flush=True)
        else:
            raise RuntimeError("35k server did not start")
        yield proc
    finally:
        proc.stdin.close()
        try:
            proc.wait(timeout=3)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()


def camera(path, stack):
    cap = cv2.VideoCapture(path, cv2.CAP_V4L2)
    stack.callback(cap.release)
    if not cap.isOpened():
        raise RuntimeError(path)
    for key, value in [
        (cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG")),
        (cv2.CAP_PROP_FRAME_WIDTH, 640),
        (cv2.CAP_PROP_FRAME_HEIGHT, 480),
        (cv2.CAP_PROP_FPS, FPS),
        (cv2.CAP_PROP_BUFFERSIZE, 1),
    ]:
        cap.set(key, value)
    return Feed(cap, stack)


class Feed:
    """Keep blocking V4L reads off the control loop."""

    def __init__(self, cap, stack):
        self.latest = None
        self.stop = threading.Event()
        self.ready = threading.Event()
        thread = threading.Thread(target=self.read, args=(cap,), daemon=True)
        thread.start()
        stack.callback(thread.join, 1)
        stack.callback(self.stop.set)
        if not self.ready.wait(4):
            raise TimeoutError("No frames")

    def read(self, cap):
        while not self.stop.is_set():
            ok, frame = cap.read()
            if not ok:
                self.latest = None
                return
            self.latest = (time.monotonic(), frame)
            self.ready.set()


def capture(cams):
    pair = [cam.latest for cam in cams]
    if any(x is None for x in pair):
        raise RuntimeError("Camera unavailable")
    stamp = min(t for t, _ in pair)
    if time.monotonic() - stamp > 0.1:
        raise TimeoutError("Stale camera")
    return stamp, [frame for _, frame in pair]


def control(proc, robot, cams, args, pool, limits):
    def state():
        obs = robot.get_observation()
        return vector([obs[k + ".pos"] for k in JOINTS])

    def query():
        start, images = capture(cams)
        return start, pool.submit(request, proc, packet(images, state(), args.task))

    for _ in range(3):
        _, warm = query()
        warm.result(timeout=15)
    previous = state()
    plan = None
    awaiting = None
    now = time.monotonic()
    deadline = now + args.seconds
    origin = start = next_query = tick = now
    while time.monotonic() < deadline:
        time.sleep(max(0, tick - time.monotonic()))
        now = time.monotonic()
        if now >= deadline:
            break
        capture(cams)
        if proc.poll() is not None:
            raise RuntimeError("SSH disconnected")
        if awaiting is not None:
            if now - start > 0.8:
                raise TimeoutError("Late reply; stopping")
            if awaiting.done():
                plan, ms = awaiting.result()
                origin = start
                awaiting = None
                print(
                    f"server {ms:.1f} ms, capture to control {(now - origin) * 1000:.1f} ms",
                    flush=True,
                )
        if awaiting is None and now >= next_query:
            start, awaiting = query()
            next_query = now + 15 / FPS
        if plan is not None:
            current = state()
            now = time.monotonic()
            if now >= deadline:
                break
            if awaiting is not None and now - start > 0.8:
                raise TimeoutError("Capture or reply timeout")
            if args.execute:
                target = command(plan, now - origin, current, previous, limits)
                sent = robot.send_action(
                    dict(zip([j + ".pos" for j in JOINTS], target.tolist()))
                )
                previous = vector([sent[j + ".pos"] for j in JOINTS])
            elif now - origin >= 50 / FPS:
                raise TimeoutError("Expired shadow plan")
        tick = max(tick + 1 / FPS, now + 1 / FPS)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--netid", required=True)
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--task", choices=TASKS, required=True)
    p.add_argument(
        "--seconds", type=int, default=15, choices=range(1, 61), metavar="1..60"
    )
    p.add_argument("--execute", action="store_true")
    args = p.parse_args()
    cfg = json.loads(args.config.read_text())
    limits = envelope(cfg) if args.execute else None
    paths = [str(Path(cfg[k]).resolve(strict=True)) for k in ("front", "wrist", "port")]
    if len(set(paths)) != 3:
        raise ValueError("Devices must be distinct")
    from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig

    robot = SO101Follower(
        SO101FollowerConfig(
            port=cfg["port"],
            id=cfg["id"],
            use_degrees=True,
            max_relative_target=dict(zip(JOINTS, limits[2].tolist()))
            if args.execute
            else None,
        )
    )
    if not robot.calibration:
        raise RuntimeError("Missing follower calibration")
    with (
        ThreadPoolExecutor(max_workers=1) as pool,
        connect(args.netid) as proc,
        ExitStack() as stack,
    ):
        cams = [camera(path, stack) for path in paths[:2]]
        _, frames = capture(cams)
        preview = np.hstack(frames)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "front-wrist.jpg"
            if not cv2.imwrite(str(path), preview):
                raise RuntimeError("Preview failed")
            if (
                input(f"Inspect {path} (front left, wrist right). Type y to confirm: ")
                != "y"
            ):
                return
        robot.bus.connect()
        stack.callback(robot.bus.disconnect, False)
        if not robot.is_calibrated:
            raise RuntimeError("Calibration mismatch")
        if args.execute:
            if (
                input("Supported arm, stop switch ready. Type MOVE to enable motion: ")
                != "MOVE"
            ):
                return
            obs = robot.get_observation()
            initial = vector([obs[k + ".pos"] for k in JOINTS])
            if np.any(initial < limits[0]) or np.any(initial > limits[1]):
                raise ValueError("Starting state outside configured limits")
            stack.callback(robot.bus.disable_torque)
            robot.configure()
        control(proc, robot, cams, args, pool, limits)


if __name__ == "__main__":
    main()
