"""Figures for the final presentation, one chart per file, from the recorded real-robot runs of 2026-12-10, the
simulation experiments (E1, E2) and the calibration results.

    python3 experiments/presentation_figures.py        # ROS sourced (reads the bags); writes ~/roomrunner_data/presentation/fig

Reference for the real-robot localization error: the overhead camera's view of the robot's body (its floor
calibration fits the 4 floor tags exactly; a few cm). Units: m, cm, s, degrees.
"""
import csv
import math
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import rosbag2_py
import yaml
from rclpy.serialization import deserialize_message
from rosidl_runtime_py.utilities import get_message

HOME = Path.home()
RUNS = HOME / "roomrunner_data/real_picks"
DATA = Path(__file__).resolve().parent / "data"
OUT = HOME / "roomrunner_data/presentation/fig"
MARKERS = {m["id"]: m["position"] for m in yaml.safe_load(open(
    Path(__file__).resolve().parents[1] / "assignment_04/aruco_localization/config/classroom_map.yaml"))["markers"]}
INK, MUTED, GRID, BG = "#14213D", "#5B6577", "#DDE2E8", "#FBFBF8"
BLUE, GREEN, ORANGE, RED, VIOLET = "#2F6FDE", "#1F8A4C", "#E07A1F", "#C0392B", "#7D5FB2"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 15, "axes.titlesize": 17, "axes.labelsize": 15,
                     "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.spines.top": False,
                     "axes.spines.right": False, "figure.facecolor": BG, "axes.facecolor": BG,
                     "savefig.facecolor": BG, "figure.dpi": 110, "legend.frameon": False})


def yaw_of(q):
    return math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))


def read(bag, topics):
    r = rosbag2_py.SequentialReader()
    r.open(rosbag2_py.StorageOptions(uri=str(bag), storage_id="mcap"), rosbag2_py.ConverterOptions("", ""))
    types = {t.name: t.type for t in r.get_all_topics_and_types()}
    r.set_filter(rosbag2_py.StorageFilter(topics=[t for t in topics if t in types]))
    out = defaultdict(list)
    while r.has_next():
        t, raw, ts = r.read_next()
        out[t].append((ts / 1e9, deserialize_message(raw, get_message(types[t]))))
    return out


def save(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / name)
    plt.close(fig)
    print("wrote", name)


def localization_pairs(bag, camera_x=0.132, camera_z=0.043):
    """For each overhead sighting of the robot (robot standing still): EKF error, and every wall-marker range
    measured within 1 s against the range from the overhead position."""
    d = read(bag, ["/robot_pose", "/overhead_robot_body", "/detected_markers", "/base_commands", "/arm_state",
                   "/initialpose"])
    seeds = [t for t, _ in d["/initialpose"]]
    arm = np.array([(t, *m.data[:3]) for t, m in d["/arm_state"]]).reshape(-1, 4)
    pose = np.array([(t, m.pose.position.x, m.pose.position.y, yaw_of(m.pose.orientation)) for t, m in d["/robot_pose"]])
    moving = [t for t, m in d["/base_commands"] if any(abs(v) > 1e-6 for v in m.data)]
    ekf, ranges = [], []
    for tb, b in d["/overhead_robot_body"]:
        if not len(pose) or any(abs(tb - tm) < 2.0 for tm in moving):
            continue
        if len(arm):                     # the arm folded (travel pose): the body the overhead sees is the base
            j = min(np.searchsorted(arm[:, 0], tb), len(arm) - 1)
            if abs(arm[j, 2] + 97) > 8 or abs(arm[j, 3] - 94) > 8:
                continue
        i = np.searchsorted(pose[:, 0], tb)
        if i == 0 or i >= len(pose):
            continue
        x, y, yaw = pose[i, 1:]
        bx, by = b.pose.position.x, b.pose.position.y
        if not any(0 <= tb - ts < 3.0 for ts in seeds):      # just re-seeded from this very sighting: not a test
            ekf.append((tb, math.hypot(x - bx, y - by)))
        cx, cy = bx + camera_x * math.cos(yaw), by + camera_x * math.sin(yaw)
        for tm, m in d["/detected_markers"]:
            if abs(tm - tb) > 1.0:
                continue
            for k in m.markers:
                if k.id not in MARKERS:
                    continue
                mx, my, mz = MARKERS[k.id]
                truth = math.sqrt((mx - cx) ** 2 + (my - cy) ** 2 + (mz - camera_z) ** 2)
                seen = math.sqrt(k.pose.position.x ** 2 + k.pose.position.y ** 2 + k.pose.position.z ** 2)
                ranges.append((truth, seen, k.id, tb))
    return np.array(ekf).reshape(-1, 2), np.array(ranges).reshape(-1, 4)


def main():
    OUT.mkdir(parents=True, exist_ok=True)

    # 1. calibration errors (reprojection RMS, px)
    fig, ax = plt.subplots(figsize=(12, 5.4))
    rows = [("Overhead phone lens, round 1 (25 boards, centre only)", 0.51, MUTED),
            ("Overhead phone lens, round 2 (36 boards, whole view)", 0.26, BLUE),
            ("Robot front camera, Assignment 04 (33 boards)", 0.41, MUTED),
            ("Robot front camera, 12-10 recalibration (30 boards)", 0.18, BLUE)]
    ax.barh([r[0] for r in rows][::-1], [r[1] for r in rows][::-1], color=[r[2] for r in rows][::-1], height=0.55)
    for i, r in enumerate(rows[::-1]):
        ax.text(r[1] + 0.01, i, f"{r[1]:.2f} px", va="center", color=INK, fontsize=15)
    ax.set_xlabel("RMS reprojection error (px)")
    ax.set_xlim(0, 0.65)
    ax.set_title("Lens calibration (Zhang's method, checkerboard 10 x 7 inner corners)", loc="left", color=INK)
    save(fig, "calibration_lens.png")

    # 2. overhead floor calibration: per-tag error of the full pose fit vs the floor homography
    fig, ax = plt.subplots(figsize=(11, 5.4))
    tags = ["tag 30", "tag 31", "tag 32", "tag 33"]
    before = [15.5, 10.5, 9.5, 13.9]       # pose fit, tag 31 at its old (wrong) position
    after = [5.6, 6.6, 6.1, 5.2]           # pose fit, tag 31 re-taped
    x = np.arange(4)
    ax.bar(x - 0.2, before, 0.38, color=MUTED, label="pose fit, tag 31 mis-taped (73 px)")
    ax.bar(x + 0.2, after, 0.38, color=BLUE, label="pose fit, tag 31 re-taped (34 px)")
    ax.axhline(0, color=GREEN, lw=3)
    ax.text(3.45, 0.6, "homography: 0 at the tags", color=GREEN, ha="right", fontsize=14)
    ax.set_xticks(x, tags)
    ax.set_ylabel("tag position error (cm)")
    ax.set_title("Overhead floor calibration: where each floor tag lands", loc="left", color=INK)
    ax.legend(loc="upper right")
    save(fig, "calibration_overhead.png")

    # 3. wall-marker range accuracy (front camera) vs the overhead reference
    groups = [("before: map size 20.65 cm, old lens", RUNS / "run_20261210_home/bag5", 0.2065 / 0.1874, RED),
              ("after: 18.3 cm + new lens", None, 1.0, GREEN)]
    after_ranges, ekf_err = [], {}
    for run in ("run_20261210_door", "run_20261210_final"):
        e, r = localization_pairs(RUNS / run / "bag")
        after_ranges.append(r)
        ekf_err[run] = e
    before_e, before_r = localization_pairs(RUNS / "run_20261210_home/bag5")
    fig, ax = plt.subplots(figsize=(11, 6))
    rel_err = {}
    marker_colour = {1: ORANGE, 2: BLUE, 4: VIOLET, 7: GREEN}
    sets = [("before (map size 20.65 cm, A04 lens)", before_r, 0.2065 / 0.1874, "o"),
            ("after (18.3 cm, new lens)", np.vstack(after_ranges), 1.0, "s")]
    for label, r, scale, shape in sets:
        if not len(r):
            continue
        for mid in sorted({int(v) for v in r[:, 2]}):
            rm = r[r[:, 2] == mid]
            points = np.array([(rm[rm[:, 3] == tb][0, 0], np.mean(rm[rm[:, 3] == tb][:, 1]) * scale)
                               for tb in sorted(set(rm[:, 3]))])
            err = 100 * (points[:, 1] - points[:, 0]) / points[:, 0]
            rel_err[f"{label} M{mid}"] = err
            ax.scatter(points[:, 0], points[:, 1], s=70, marker=shape, alpha=0.8, color=marker_colour.get(mid, MUTED),
                       edgecolor="white", label=f"{label}, marker {mid}: {np.median(err):+.1f} % (n={len(points)})")
    lim = [1.0, 2.4]
    ax.plot(lim, lim, color=INK, lw=1.2, ls="--", label="measured = reference")
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    ax.set_xlabel("reference range from the overhead camera (m)")
    ax.set_ylabel("range measured by the front camera (m)")
    ax.set_title("Wall-marker distance vs the overhead reference (arm folded, robot still)", loc="left", color=INK)
    ax.legend(loc="upper left", fontsize=12)
    save(fig, "marker_range.png")

    # 4. EKF error vs the overhead reference (robot standing still), before and after the fixes
    fig, ax = plt.subplots(figsize=(11, 5.6))
    sets = [("before (19:28-20:40)", before_e, RED)] + [
        ("after, violet mission" if k.endswith("door") else "after, drop mission", v, GREEN if k.endswith("door") else BLUE)
        for k, v in ekf_err.items()]
    data, labels, colours = [], [], []
    for label, e, c in sets:
        if len(e):
            data.append(100 * e[:, 1])
            labels.append(f"{label}\nn={len(e)}, RMSE {100 * math.sqrt(np.mean(e[:, 1] ** 2)):.1f} cm")
            colours.append(c)
    bp = ax.boxplot(data, vert=True, patch_artist=True, widths=0.5, medianprops={"color": INK})
    for patch, c in zip(bp["boxes"], colours):
        patch.set_facecolor(c)
        patch.set_alpha(0.55)
    ax.set_xticks(range(1, len(labels) + 1), labels, fontsize=13)
    ax.set_ylabel("|EKF - overhead| (cm)")
    ax.set_title("EKF position error against the overhead camera", loc="left", color=INK)
    save(fig, "ekf_vs_overhead.png")

    # 5. simulation E1: RMSE of odometry / particle filter / EKF at the checkpoints
    rmse = {}
    for f in ("e1_checkpoints_tuned.csv",):
        rows = list(csv.DictReader(open(DATA / f)))
        for k in ("odom", "pf", "ekf"):
            if f"{k}_x" in rows[0]:
                e = [math.hypot(float(r[f"{k}_x"]) - float(r["true_x"]), float(r[f"{k}_y"]) - float(r["true_y"]))
                     for r in rows]
                rmse[k] = (100 * math.sqrt(np.mean(np.square(e))), len(e))
    fig, ax = plt.subplots(figsize=(10, 5.4))
    names = {"odom": "wheel odometry", "pf": "particle filter (A04)", "ekf": "EKF (ours)"}
    keys = [k for k in ("odom", "pf", "ekf") if k in rmse]
    ax.bar([names[k] for k in keys], [rmse[k][0] for k in keys], color=[MUTED, ORANGE, BLUE], width=0.55)
    for i, k in enumerate(keys):
        ax.text(i, rmse[k][0] + 0.12, f"{rmse[k][0]:.1f} cm", ha="center", color=INK)
    ax.set_ylim(0, max(v for v, _ in rmse.values()) * 1.25)
    ax.set_ylabel("position RMSE (cm)")
    ax.set_title(f"E1 (simulation): error vs ground truth at {rmse[keys[0]][1]} checkpoints", loc="left", color=INK)
    save(fig, "e1_sim_rmse.png")

    # 6. path following: cross-track error per A* leg
    legs = []
    for run, label in (("run_20261210_door", "3-mission run"), ("run_20261210_final", "drop mission")):
        d = read(RUNS / run / "bag", ["/robot_pose", "/planned_path"])
        pose = np.array([(t, m.pose.position.x, m.pose.position.y) for t, m in d["/robot_pose"]])
        paths = [(t, np.array([(p.pose.position.x, p.pose.position.y) for p in m.poses]))
                 for t, m in d["/planned_path"] if len(m.poses) > 1]
        for i, (tp, p) in enumerate(paths):
            t_end = paths[i + 1][0] if i + 1 < len(paths) else tp + 40
            seg = pose[(pose[:, 0] >= tp) & (pose[:, 0] <= t_end)]
            if len(seg) < 3:
                continue
            step = np.hypot(np.diff(seg[:, 1]), np.diff(seg[:, 2]))
            seg = seg[1:][step > 0.002]
            if len(seg) < 3:
                continue
            ct = []
            for q in seg[:, 1:]:
                best = min(float(np.linalg.norm(q - (a + np.clip(np.dot(q - a, b - a) / max(np.dot(b - a, b - a), 1e-9), 0, 1) * (b - a))))
                           for a, b in zip(p[:-1], p[1:]))
                ct.append(best)
            length = float(np.sum(np.hypot(np.diff(p[:, 0]), np.diff(p[:, 1]))))
            if length >= 0.3:                # short ones are the straight final nudges next to a cube
                legs.append((f"{label}, {length:.2f} m", 100 * np.array(ct)))
    legs.append(("go-home test (12-10 am), 1.14 m", np.array([1.8, 2.1])))
    fig, ax = plt.subplots(figsize=(12, 6))
    means = [np.mean(c) for _, c in legs]
    maxes = [np.max(c) for _, c in legs]
    y = np.arange(len(legs))[::-1]
    ax.barh(y + 0.2, means, 0.38, color=BLUE, label="mean")
    ax.barh(y - 0.2, maxes, 0.38, color=ORANGE, label="max")
    ax.set_yticks(y, [l for l, _ in legs], fontsize=13)
    ax.set_xlabel("cross-track error e (cm)")
    allc = np.concatenate([c for _, c in legs[:-1]])
    ax.text(0.98, 0.04, f"all real legs: mean {np.mean(allc):.1f} cm, 95th pct {np.percentile(allc, 95):.1f} cm",
            transform=ax.transAxes, ha="right", color=INK, fontsize=14)
    ax.set_title("Path following on the real robot: distance from the A* path", loc="left", color=INK)
    ax.legend()
    save(fig, "path_tracking.png")

    # 7. task planning (E2): success rate per planner
    rows = list(csv.DictReader(open(DATA / "e2_trials.csv")))
    by = defaultdict(list)
    for r in rows:
        by[r["planner"]].append((int(r["success"]), float(r["seconds"] or 0)))
    order = [("mock", "rule-based parser"), ("direct", "LLM writes the steps"), ("llmp", "LLM + PDDL planner (ours)")]
    fig, ax = plt.subplots(figsize=(11, 5.4))
    vals = [100 * np.mean([s for s, _ in by[k]]) for k, _ in order]
    ax.bar([n for _, n in order], vals, color=[MUTED, ORANGE, BLUE], width=0.55)
    for i, (k, _) in enumerate(order):
        ok = sum(s for s, _ in by[k])
        ax.text(i, vals[i] + 1.5, f"{ok}/{len(by[k])}  ({vals[i]:.0f} %)", ha="center", color=INK)
    ax.set_ylim(0, 112)
    ax.set_ylabel("valid, correct plans (%)")
    ax.set_title("E2: language requests turned into executable plans (20 requests x 3 runs)", loc="left", color=INK)
    save(fig, "e2_planning.png")

    # 8. ACT pick success per try, as the deployment was fixed (tallies from the 12-10 run logs)
    stages = [("as first deployed\n(30 steps/s, 15 s,\n5 deg/step)", 1, 42),
              ("full trained length\n(450 steps)", 1, 13),
              ("paced like rollout\n(15 steps/s, 25 deg/step)\ndoor open", 2, 21),
              ("same, room as in\ntraining (door closed)", 3, 12)]
    fig, ax = plt.subplots(figsize=(12, 5.8))
    rate = [100 * s / n for _, s, n in stages]
    ax.bar([s[0] for s in stages], rate, color=[MUTED, MUTED, ORANGE, GREEN], width=0.55)
    for i, (_, s, n) in enumerate(stages):
        ax.text(i, rate[i] + 0.8, f"{s}/{n} ({rate[i]:.0f} %)", ha="center", color=INK)
    ax.set_ylabel("picks per ACT try (%)")
    ax.set_ylim(0, 32)
    ax.set_title("ACT pick success per try on the real robot", loc="left", color=INK)
    ax.tick_params(axis="x", labelsize=12)
    save(fig, "act_success.png")
    print({k: f"{np.median(v):+.1f} % (n={len(v)})" for k, v in rel_err.items()})


if __name__ == "__main__":
    main()
