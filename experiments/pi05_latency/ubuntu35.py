"""Ubuntu SO-101 client. Shadow mode never writes goal positions."""

import argparse
import contextlib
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
from models import MODELS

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


def expect(proc, expected):
    for line in proc.stdout:
        line = line.strip()
        if line == expected:
            return
        if line.startswith((b"READY", b"SELECT", b"RESULT")):
            raise RuntimeError(f"Unexpected response while waiting for {expected!r}")
        print(line.decode(errors="replace"), flush=True)
    raise RuntimeError("Torch session ended. Check the queue and synced code.")


def select_model(proc, name, current):
    path = MODELS[name]
    if name == current:
        return
    if current is not None:
        proc.stdin.write(b"UNLOAD\n")
        proc.stdin.flush()
        expect(proc, b"SELECT")
    print(f"Loading {name} ({path})", flush=True)
    proc.stdin.write(name.encode() + b"\n")
    proc.stdin.flush()
    expect(proc, f"READY {path} bounded3".encode())
    print(f"Verified {path}", flush=True)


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
            "bash /scratch/$USER/roomrunner_latency/vla/torch_vla.sh session",
        ],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
    )
    try:
        expect(proc, b"SELECT")
        yield proc
    finally:
        with contextlib.suppress(BrokenPipeError):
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

    return awaiting


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--netid", required=True)
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--task", choices=TASKS, required=True)
    p.add_argument(
        "--seconds", type=int, default=15, choices=range(1, 61), metavar="1..60"
    )
    p.add_argument("--shadow-seconds", type=int, choices=range(1, 61))
    p.add_argument("--execute", action="store_true")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--model", choices=MODELS, default="pi35")
    mode.add_argument(
        "--menu", action="store_true", help="Run multiple trials in one allocation"
    )
    args = p.parse_args()
    cfg = json.loads(args.config.read_text())
    limits = envelope(cfg) if args.execute else None
    paths = [str(Path(cfg[k]).resolve(strict=True)) for k in ("front", "wrist", "port")]
    if len(set(paths)) != 3:
        raise ValueError("Devices must be distinct")
    cfg.update(zip(("front", "wrist", "port"), paths))
    with ThreadPoolExecutor(max_workers=1) as pool, connect(args.netid) as proc:
        current = None
        shadowed = set()
        while True:
            trial = argparse.Namespace(**vars(args))
            if args.menu:
                choice = input(
                    "1 smol55 | 2 smol20 | 3 pi35 | 4 smol60 | q quit > "
                ).strip()
                if choice == "q":
                    return
                if choice not in ("1", "2", "3", "4"):
                    continue
                trial.model = list(MODELS)[int(choice) - 1]
                task = input(f"Task red/yellow [{args.task}] > ").strip() or args.task
                if task not in TASKS:
                    continue
                trial.task = task
                trial.execute = False
                if args.execute and (trial.model, task) in shadowed:
                    trial.execute = (
                        input("Enter run for supervised motion, Enter for shadow > ")
                        == "run"
                    )
            if not trial.execute and args.shadow_seconds is not None:
                trial.seconds = args.shadow_seconds
            select_model(proc, trial.model, current)
            current = trial.model
            print(
                current,
                trial.task,
                "MOTION" if trial.execute else "SHADOW",
                trial.seconds,
                "seconds",
            )
            if run_trial(proc, pool, trial, cfg, limits) and not trial.execute:
                shadowed.add((current, trial.task))
            if not args.menu:
                return


def run_trial(proc, pool, args, cfg, limits):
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
    with ExitStack() as stack:
        cams = [camera(path, stack) for path in (cfg["front"], cfg["wrist"])]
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
            stack.callback(robot.bus.disable_torque, num_retry=2)
            # Do not let the upstream torque_disabled context enable torque
            # on exit before the position targets have been initialized.
            bus = robot.bus
            bus.disable_torque()
            bus.configure_motors()
            for motor in bus.motors:
                bus.set_operating_mode("position", motor)
                bus.write("P_Coefficient", motor, robot.config.position_p_coefficient)
                bus.write("I_Coefficient", motor, robot.config.position_i_coefficient)
                bus.write("D_Coefficient", motor, robot.config.position_d_coefficient)
                if motor == "gripper":
                    bus.write("Max_Torque_Limit", motor, 500)
                    bus.write("Protection_Current", motor, 250)
                    bus.write("Overload_Torque", motor, 25)
            raw = bus.sync_read("Present_Position", normalize=False)
            normalized = bus.sync_read("Present_Position")
            current = vector([normalized[k] for k in JOINTS])
            if np.any(current < limits[0]) or np.any(current > limits[1]):
                raise ValueError("Arm moved outside local envelope before torque enable")
            latest = bus.sync_read("Present_Position", normalize=False)
            if any(abs(latest[k] - raw[k]) > 3 for k in raw):
                raise RuntimeError("Arm moved while preparing hold targets")
            # STS3215 firmware can enable torque when receiving a goal.
            # This is the first energizing command, after operator MOVE.
            bus.sync_write("Goal_Position", raw, normalize=False)
            if bus.sync_read("Goal_Position", normalize=False, num_retry=1) != raw:
                raise RuntimeError("Hold target readback mismatch")
            bus.enable_torque(num_retry=1)
            if not all(bus.sync_read("Torque_Enable", normalize=False).values()):
                raise RuntimeError("Not all motors enabled")
        pending = control(proc, robot, cams, args, pool, limits)
    # Torque and camera cleanup happen before draining the last response.
    if pending is not None:
        pending.result(timeout=1)
    return True


if __name__ == "__main__":
    main()
