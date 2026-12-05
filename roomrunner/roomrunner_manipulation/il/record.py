"""Record the pickup demonstrations for one object with the leader arm (LeRobot lerobot-record).

    python record.py --object violet_cuboid               # free placement: 50 episodes, the object anywhere
    python record.py --object violet_cuboid --episodes 20 # fewer (e.g. a second session; it appends)
    python record.py --object violet_cuboid --mat         # the old way: the taped mat crosses, in a fixed plan
    python record.py --object violet_cuboid --mat --start 12   # go on from episode 12 of the mat plan
    python record.py --object violet_cuboid --dry-run     # only print what it would do and the command
    python record.py --object violet_cuboid --practice    # 5 warm-up episodes into a separate, throwaway dataset
    python record.py --object violet_cuboid --no-display  # no camera window (least CPU)
    python record.py --object violet_cuboid --no-timer-window   # the countdown in the terminal only

Before: stop every ROS launch (LeRobot and robot_node cannot share the motor board), fix the robot in
place, fill in il_pick.yaml (leader port, cameras).

Free placement (default): no mat. Each reset, put the object somewhere new in the area of il_pick.yaml
free_placement (the same area as manipulation.yaml act_region), turned a new way; ACT learns from the
cameras where it is. With --mat it prints a plan instead: for each episode the mat cross and the yaw.
During recording: the episode runs episode_time_s; then reset_time_s to move the object and bring the
leader arm back to its start pose. Keys: right arrow = end the episode early, left arrow = record this
episode again, Esc = stop and save. A countdown (episode, recording or reset, seconds left) is shown in
the terminal and in a large window on top (episode_timer.py).
The camera window (Rerun) shows the raw images (compressed ones stayed black in it on the mini PC).
The videos are encoded while recording (streaming_encoding), so the arm does not freeze between episodes.
All sessions go into the same dataset (lerobot-record --resume); a log of which episode is which position
is kept next to it (<dataset root>_episodes.csv), for the report.
"""
import argparse
import csv
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

from episode_timer import run_with_timer
from il_tools import episode_plan, load_config


def camera_argument(cameras):
    parts = [f"{name}: {{type: opencv, index_or_path: '{c['path']}', width: {c['width']}, height: {c['height']}, "
             f"fps: {c['fps']}{', fourcc: ' + c['fourcc'] if c.get('fourcc') else ''}}}"
             for name, c in cameras.items() if c]          # wrist: null = front camera only
    return "{" + ", ".join(parts) + "}"


def recorded_episodes(root):
    info = Path(root) / "meta" / "info.json"
    return json.loads(info.read_text())["total_episodes"] if info.exists() else 0


def setup_problems(cfg):
    problems = []
    if not cfg["leader"]["port"]:
        problems.append("leader.port is empty (lerobot-find-port)")
    for name, cam in cfg["cameras"].items():
        if cam and not cam["path"]:
            problems.append(f"cameras.{name}.path is empty (lerobot-find-cameras opencv)")
    calibration = Path.home() / ".cache/huggingface/lerobot/calibration"
    if not (calibration / "robots" / "so_follower" / f"{cfg['robot']['id']}.json").exists():
        problems.append(f"no follower calibration {cfg['robot']['id']}.json: run make_arm_calibration.py")
    if not (calibration / "teleoperators" / "so_leader" / f"{cfg['leader']['id']}.json").exists():
        problems.append(f"no leader calibration {cfg['leader']['id']}.json: lerobot-calibrate the leader arm")
    if subprocess.run(["pgrep", "-f", "robot_node"], capture_output=True).returncode == 0:
        problems.append("robot_node (ROS) is running: stop the ROS launch first, it holds the motor board")
    return problems


def placement_plan(n, seed=6003):
    """Where to put the cube in each of n episodes, as text shown by the timer during the resets.
    Rows: cm ahead of the base's front edge; columns: cm left or right of the robot's axis. Near and middle
    are asked twice as often as far: the first 45 episodes had none near and few in the middle, and a mission
    stops with the cube about 13.5 cm ahead of the front edge (robot.yaml reach.standoff 0.24 m)."""
    import random
    rows = [(8, 2), (12, 2), (16, 1)]                                   # (cm ahead of the front edge, weight)
    columns = [(-8, "8 cm right"), (-4, "4 cm right"), (0, "centre"), (4, "4 cm left"), (8, "8 cm left")]
    cycle = [f"{ahead} cm ahead, {side}" for ahead, weight in rows for _, side in columns for _ in range(weight)]
    rng, plan = random.Random(seed), []
    while len(plan) < n:
        block = cycle[:]
        rng.shuffle(block)
        plan += block
    return plan[:n]


def empty_session(root):
    """A session stopped before its first episode leaves a dataset folder with no episode, which
    lerobot-record cannot go on from. Move it to the trash (recoverable) and start again."""
    print(f"{root} has no saved episode (a session stopped before its first one): moving it to the trash.")
    if subprocess.run(["gio", "trash", str(root)]).returncode != 0:
        root.rename(root.with_name(root.name + f"_empty_{time.strftime('%Y%m%d_%H%M%S')}"))


def main():
    cfg = load_config()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--object", required=True, choices=sorted(cfg["objects"]))
    parser.add_argument("--episodes", type=int, default=cfg["free_placement"]["episodes"],
                        help="free placement: how many episodes this session")
    parser.add_argument("--mat", action="store_true", help="the taped mat crosses in a fixed plan (old way)")
    parser.add_argument("--start", type=int, default=1, help="--mat: first episode of this object's plan (1-based)")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--practice", action="store_true", help="5 episodes into ~/roomrunner_data/practice_pick")
    parser.add_argument("--no-timer-window", action="store_true",
                        help="countdown in the terminal only, no separate timer window")
    parser.add_argument("--no-display", action="store_true",
                        help="no camera window: the least CPU (raw images in it made the arm lag on the mini PC)")
    args = parser.parse_args()

    if args.mat:
        plan = episode_plan(cfg, args.object)[args.start - 1:]
    else:
        plan = [("free", (None, None), None)] * args.episodes
    if args.practice:
        plan = plan[:5]
        cfg["dataset"]["root"] = str(Path(cfg["dataset"]["root"]).parent / "practice_pick")
        cfg["dataset"]["repo_id"] = "team1/practice_pick"
    if not plan:
        sys.exit("Nothing left in this object's plan.")
    d, obj = cfg["dataset"], cfg["objects"][args.object]
    print(f"\n{args.object} ({' x '.join(map(str, obj['size_cm']))} cm), task \"{obj['task']}\": "
          f"{len(plan)} episodes of {d['episode_time_s']} s, {d['reset_time_s']} s to reset\n")
    if args.mat:
        print(" episode  mat  base x, y (cm)  yaw")
        for i, (pid, (x, y), yaw) in enumerate(plan, args.start):
            print(f"   {i:3d}    {pid:4s} {100 * x:5.1f} {100 * y:+6.1f}    {yaw:3d} deg")
    else:
        area = cfg["free_placement"]
        edge = cfg["front_edge_x"]
        print(f"Free placement: each reset put the object somewhere NEW, anywhere {100 * (area['x'][0] - edge):.0f} to "
              f"{100 * (area['x'][1] - edge):.0f} cm in front of the base's front edge and up to "
              f"{100 * area['y'][1]:.0f} cm left or right of the robot's axis, turned a new way each time. Cover the "
              "whole area evenly (near, far, left, centre, right) and all orientations; not twice the same spot.")
    print("\nEach episode: start with the leader arm in the travel pose (folded down, wrist camera facing the floor), reach, grasp, lift about 5 cm, hold still "
          "until the episode ends. Same start every time; a failed grasp: left arrow and record it again.\n")

    root = Path(d["root"]).expanduser()
    if (root / "meta" / "info.json").exists() and recorded_episodes(root) == 0 and not args.dry_run:
        empty_session(root)
    before = recorded_episodes(root)
    command = ["lerobot-record",
               f"--robot.type={cfg['robot']['type']}", f"--robot.port={cfg['robot']['port']}",
               f"--robot.id={cfg['robot']['id']}", f"--robot.cameras={camera_argument(cfg['cameras'])}",
               f"--teleop.type={cfg['leader']['type']}", f"--teleop.port={cfg['leader']['port']}",
               f"--teleop.id={cfg['leader']['id']}",
               f"--dataset.repo_id={d['repo_id']}", f"--dataset.root={root}", f"--dataset.fps={d['fps']}",
               f"--dataset.single_task={obj['task']}", f"--dataset.num_episodes={len(plan)}",
               f"--dataset.episode_time_s={d['episode_time_s']}", f"--dataset.reset_time_s={d['reset_time_s']}",
               "--dataset.push_to_hub=false", f"--display_data={'false' if args.no_display else 'true'}",
               # encode the videos while recording: without it lerobot-record encodes both cameras after
               # each episode and the follower stops following the leader until that is done (seconds).
               # One encoder thread leaves the other cores for the 30 Hz control loop.
               "--dataset.streaming_encoding=true", "--dataset.encoder_threads=1"]
    if before:
        command.append("--resume=true")
    print(" ".join(f"'{c}'" if " " in c else c for c in command), "\n")
    if args.dry_run:
        return
    problems = setup_problems(cfg)
    if problems:
        sys.exit("Fix first:\n  " + "\n  ".join(problems))
    if shutil.which("lerobot-record") is None:
        sys.exit("lerobot-record not found: run this in the conda environment (conda activate ros_mujoco).")
    spots = placement_plan(len(plan), seed=6003 + before)
    if not args.mat:
        print(f"Cube spots (also shown by the timer in each reset; ahead = from the base's front edge): first one: "
              f"{spots[0]}")
    input("Robot fixed, object in place for the first episode? Press Enter to start recording...")
    run_with_timer(command, d["episode_time_s"], d["reset_time_s"], last_episode=before + len(plan),
                   spots=None if args.mat else spots,
                   window=not args.no_timer_window)

    after = recorded_episodes(root)
    if args.practice:
        print(f"\nPractice done ({after} episodes in {root}); delete that folder when you are happy.")
        return
    log = root.parent / f"{root.name}_episodes.csv"
    new = not log.exists()
    with open(log, "a", newline="") as f:
        writer = csv.writer(f)
        if new:
            writer.writerow(["episode", "object", "plan_index", "position", "x", "y", "yaw_deg", "recorded"])
        for k, (pid, (x, y), yaw) in enumerate(plan[:after - before]):
            writer.writerow([before + k, args.object, args.start + k, pid, x, y, yaw, time.strftime("%Y-%m-%d %H:%M")])
    print(f"\n{after - before} episodes recorded ({after} in the dataset). Log: {log}")
    if after - before < len(plan):
        rest = (f"--mat --start {args.start + after - before}" if args.mat
                else f"--episodes {len(plan) - (after - before)}")
        print(f"Interrupted: go on with  python record.py --object {args.object} {rest}")
    print("Check them:  python check_dataset.py")


if __name__ == "__main__":
    main()
