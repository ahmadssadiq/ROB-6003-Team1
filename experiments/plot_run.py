"""Result figures for one real-robot run, from its ROS bag (run_scripts/bag.sh).

    python3 experiments/plot_run.py ~/roomrunner_data/real_picks/run_20261210_final

Writes into <run>/plots/:
    1_maps.png          overhead grid | fused room map | room map with the A* paths, the driven track, cubes,
                        wall markers, home and the overhead camera's sightings of the robot
    2_localization.png  EKF position vs the overhead camera, its uncertainty (1 sigma), wall-marker sightings
    3_path_tracking.png distance from the planned A* path along each drive (cross-track error), speeds
    4_mission.png       mission states over time, with the LLM planning time
    5_arm.png           arm joints and gripper (command and reading) during the picks and drops
    summary.md, *.csv   the numbers
Units: metres, degrees, seconds from the request. Map frame (wall-marker map, origin below marker 2).
"""
import csv
import math
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import rosbag2_py
import yaml
from matplotlib.patches import Circle, Patch
from rclpy.serialization import deserialize_message
from rosidl_runtime_py.utilities import get_message

INK, MUTED, GRID = "#1f2933", "#6b7785", "#d9dee4"
PATH_C, TRACK_C, EKF_C, OVER_C = "#2f6fde", "#1f8a4c", "#d9822b", "#8e44ad"
CUBE_C = {"red": "#d64541", "yellow": "#e3b505", "violet": "#7d5fb2", "blue": "#2e86de"}
STATE_C = {"PARSE_TASK": "#9aa5b1", "PLAN_TO_PICKUP": "#9aa5b1", "PLAN_TO_DROPOFF": "#9aa5b1",
           "NAVIGATE": "#2f6fde", "ALIGN": "#17a2b8", "PICK": "#e67e22", "PLACE": "#8e44ad",
           "RETRY": "#c0392b", "DONE": "#1f8a4c", "FAILED": "#c0392b"}
MARKER_MAP = Path(__file__).resolve().parents[1] / "assignment_04/aruco_localization/config/classroom_map.yaml"
PLACES = Path(__file__).resolve().parents[1] / "roomrunner/roomrunner_bringup/config/places.yaml"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
                     "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 130})


def yaw_of(q):
    return math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))


def read_bag(path):
    reader = rosbag2_py.SequentialReader()
    reader.open(rosbag2_py.StorageOptions(uri=str(path), storage_id="mcap"), rosbag2_py.ConverterOptions("", ""))
    types = {t.name: t.type for t in reader.get_all_topics_and_types()}
    data = {}
    while reader.has_next():
        topic, raw, stamp = reader.read_next()
        if topic in ("/rosout",):
            msg = deserialize_message(raw, get_message(types[topic]))
            data.setdefault(topic, []).append((stamp / 1e9, msg))
            continue
        data.setdefault(topic, []).append((stamp / 1e9, deserialize_message(raw, get_message(types[topic]))))
    return data


def grid_of(msg):
    i = msg.info
    g = np.array(msg.data, np.int8).reshape(i.height, i.width)
    extent = (i.origin.position.x, i.origin.position.x + i.width * i.resolution,
              i.origin.position.y, i.origin.position.y + i.height * i.resolution)
    return g, extent


def show_grid(ax, msg, title):
    g, extent = grid_of(msg)
    img = np.ones(g.shape + (3,))
    img[g < 0] = (0.85, 0.87, 0.9)
    img[g >= 50] = (0.15, 0.18, 0.22)
    ax.imshow(img, origin="lower", extent=extent, interpolation="nearest")
    ax.set_title(title, color=INK, fontsize=11)
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.set_aspect("equal")


def cross_track(points, path):
    """Shortest distance from each point to the polyline path."""
    path = np.asarray(path)
    out = []
    for p in points:
        best = float("inf")
        for a, b in zip(path[:-1], path[1:]):
            ab = b - a
            t = 0.0 if not ab.any() else np.clip(np.dot(p - a, ab) / np.dot(ab, ab), 0, 1)
            best = min(best, float(np.linalg.norm(p - (a + t * ab))))
        out.append(best)
    return np.array(out)


def main():
    run = Path(sys.argv[1]).expanduser()
    out = run / "plots"
    out.mkdir(exist_ok=True)
    d = read_bag(run / "bag")
    status = [(t, m.state, m.detail) for t, m in d.get("/mission_status", [])]
    changes = [s for i, s in enumerate(status) if i == 0 or (s[1], s[2]) != (status[i - 1][1], status[i - 1][2])]
    requests = d.get("/task_request", [])
    t0 = requests[0][0] if requests else (changes[0][0] if changes else 0.0)
    rel = lambda t: t - t0
    end = changes[-1][0] if changes else t0
    for t, s, _ in changes:
        if s in ("DONE", "FAILED") and t > t0:
            end = t
            break
    in_run = lambda t: t0 - 2 <= t <= end + 2

    pose = np.array([(t, m.pose.position.x, m.pose.position.y, yaw_of(m.pose.orientation))
                     for t, m in d.get("/robot_pose", []) if in_run(t)])
    body = np.array([(t, m.pose.position.x, m.pose.position.y) for t, m in d.get("/overhead_robot_body", [])
                     if in_run(t)]).reshape(-1, 3)
    cov = np.array([(t, math.sqrt(max(m.pose.covariance[0], 0)), math.sqrt(max(m.pose.covariance[7], 0)),
                     math.degrees(math.sqrt(max(m.pose.covariance[35], 0))))
                    for t, m in d.get("/ekf_pose_cov", []) if in_run(t)]).reshape(-1, 4)
    seeds = [t for t, _ in d.get("/initialpose", []) if in_run(t)]
    sightings = [(t, k.id, math.sqrt(k.pose.position.x ** 2 + k.pose.position.y ** 2 + k.pose.position.z ** 2))
                 for t, m in d.get("/detected_markers", []) if in_run(t) for k in m.markers]
    paths = [(t, np.array([(p.pose.position.x, p.pose.position.y) for p in m.poses]))
             for t, m in d.get("/planned_path", []) if in_run(t) and len(m.poses) > 1]
    objects = [m for t, m in d.get("/objects", []) if t <= t0 + 1] or [m for _, m in d.get("/objects", [])]
    cubes = {o.name.split("_")[0]: (o.pose.position.x, o.pose.position.y) for o in objects[-1].objects} if objects else {}
    plans = [(t, m) for t, m in d.get("/task_spec", []) if in_run(t)]
    markers = {m["id"]: m["position"][:2] for m in yaml.safe_load(open(MARKER_MAP))["markers"]}
    home = yaml.safe_load(open(PLACES))["places"]["home"]
    rows = []                                   # summary lines

    # ---------- 1 maps ----------
    fig, axes = plt.subplots(1, 3, figsize=(17, 6.2), gridspec_kw={"width_ratios": [0.7, 1, 1]})
    over = [m for t, m in d.get("/occupancy_grid", []) if in_run(t)] or [m for _, m in d.get("/occupancy_grid", [])]
    room = [m for t, m in d.get("/room_map", []) if in_run(t)] or [m for _, m in d.get("/room_map", [])]
    if over:
        show_grid(axes[0], over[0], "Overhead camera grid (phone, 5 cm cells)")
    if room:
        show_grid(axes[1], room[-1], "Fused room map (overhead + front-camera rays)")
        show_grid(axes[2], room[-1], "A* paths and the driven track")
    ax = axes[2]
    for i, (t, p) in enumerate(paths):
        ax.plot(p[:, 0], p[:, 1], "--", color=PATH_C, lw=2, label="A* path" if i == 0 else None, zorder=3)
    if len(pose):
        ax.plot(pose[:, 1], pose[:, 2], color=TRACK_C, lw=2.2, label="driven (EKF pose)", zorder=4)
        ax.plot(*pose[0, 1:3], "o", color=TRACK_C, ms=8, zorder=5)
        ax.annotate("start", pose[0, 1:3], xytext=(6, 6), textcoords="offset points", color=TRACK_C)
    if len(body):
        ax.plot(body[:, 1], body[:, 2], "x", color=OVER_C, ms=6, mew=1.6, label="robot seen by overhead", zorder=5)
    for a in axes[1:]:
        for i, (mid, (mx, my)) in enumerate(markers.items()):
            a.plot(mx, my, "s", color=INK, ms=7, label="wall marker" if i == 0 else None, zorder=5)
            a.annotate(f"M{mid}", (mx, my), xytext=(4, 4), textcoords="offset points", fontsize=8, color=INK)
        for name, (cx, cy) in cubes.items():
            a.plot(cx, cy, "s", color=CUBE_C.get(name, "k"), ms=9, mec="white", zorder=6)
        a.plot(home["x"], home["y"], "*", color="#e67e22", ms=15, mec="white", label="home", zorder=6)
        a.set_xlim(-0.6, 3.6)
        a.set_ylim(-2.4, 1.9)
    axes[2].legend(loc="lower left", fontsize=8, framealpha=0.9)
    fig.suptitle("RoomRunner run: maps, A* plan and driven track", color=INK, fontsize=13, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(out / "1_maps.png")
    plt.close(fig)

    # ---------- 2 localization ----------
    fig, axes = plt.subplots(3, 1, figsize=(11, 9), sharex=True, gridspec_kw={"height_ratios": [1.3, 1, 1]})
    ax = axes[0]
    if len(pose):
        ax.plot(rel(pose[:, 0]), pose[:, 1], color=EKF_C, lw=1.8, label="EKF x")
        ax.plot(rel(pose[:, 0]), pose[:, 2], color=PATH_C, lw=1.8, label="EKF y")
    if len(body):
        ax.plot(rel(body[:, 0]), body[:, 1], "o", color=EKF_C, mfc="white", ms=6, label="overhead x")
        ax.plot(rel(body[:, 0]), body[:, 2], "o", color=PATH_C, mfc="white", ms=6, label="overhead y")
        if len(pose):
            ex = [math.hypot(bx - np.interp(bt, pose[:, 0], pose[:, 1]), by - np.interp(bt, pose[:, 0], pose[:, 2]))
                  for bt, bx, by in body]
            rows.append(f"| EKF vs overhead camera (robot body), {len(ex)} sightings | mean {100 * np.mean(ex):.1f} cm, "
                        f"max {100 * np.max(ex):.1f} cm |")
    for s in seeds:
        ax.axvline(rel(s), color=OVER_C, lw=1, ls=":")
    ax.set_ylabel("position (m)")
    ax.set_title("Robot position: EKF (wall markers + odometry) and the overhead camera; dotted = re-seed",
                 color=INK, loc="left")
    ax.legend(ncol=4, fontsize=8, loc="best")
    ax = axes[1]
    if len(cov):
        ax.plot(rel(cov[:, 0]), 100 * cov[:, 1], color=EKF_C, label="sigma x (cm)")
        ax.plot(rel(cov[:, 0]), 100 * cov[:, 2], color=PATH_C, label="sigma y (cm)")
        ax2 = ax.twinx()
        ax2.plot(rel(cov[:, 0]), cov[:, 3], color=MUTED, lw=1, label="sigma heading (deg)")
        ax2.set_ylabel("heading (deg)", color=MUTED)
        ax2.grid(False)
        rows.append(f"| EKF 1-sigma (median over the run) | x {100 * np.median(cov[:, 1]):.1f} cm, "
                    f"y {100 * np.median(cov[:, 2]):.1f} cm, heading {np.median(cov[:, 3]):.1f} deg |")
    ax.set_ylabel("1 sigma (cm)")
    ax.set_title("EKF uncertainty", color=INK, loc="left")
    ax.legend(fontsize=8, loc="upper left")
    ax = axes[2]
    if sightings:
        s = np.array(sightings)
        sc = ax.scatter(rel(s[:, 0]), s[:, 1], c=s[:, 2], cmap="viridis", s=10)
        fig.colorbar(sc, ax=ax, pad=0.01).set_label("range (m)")
        ids = sorted({int(i) for i in s[:, 1]})
        ax.set_yticks(ids)
        rows.append(f"| Wall-marker sightings | {len(s)} ({', '.join(f'M{i}: {int((s[:, 1] == i).sum())}' for i in ids)}); "
                    f"range {s[:, 2].min():.2f}-{s[:, 2].max():.2f} m |")
    ax.set_ylabel("marker id")
    ax.set_xlabel("time from the request (s)")
    ax.set_title("Wall markers seen by the front camera (colour = distance)", color=INK, loc="left")
    shade_states(axes, changes, rel)
    fig.tight_layout()
    fig.savefig(out / "2_localization.png")
    plt.close(fig)

    # ---------- 3 path tracking ----------
    fig, axes = plt.subplots(2, 1, figsize=(11, 6.5), sharex=True)
    leg_rows = []
    for i, (tp, p) in enumerate(paths):
        t_end = paths[i + 1][0] if i + 1 < len(paths) else end
        seg = pose[(pose[:, 0] >= tp) & (pose[:, 0] <= t_end)] if len(pose) else np.zeros((0, 4))
        moving = seg[np.r_[False, np.hypot(np.diff(seg[:, 1]), np.diff(seg[:, 2])) > 0.002]] if len(seg) > 1 else seg
        if len(moving) < 3:
            continue
        ct = cross_track(moving[:, 1:3], p)
        length = float(np.sum(np.hypot(np.diff(p[:, 0]), np.diff(p[:, 1]))))
        driven = float(np.sum(np.hypot(np.diff(moving[:, 1]), np.diff(moving[:, 2]))))
        axes[0].plot(rel(moving[:, 0]), 100 * ct, lw=1.8, label=f"leg {i + 1}: {length:.2f} m path")
        leg_rows.append((i + 1, round(length, 3), round(driven, 3), round(float(np.mean(ct)) * 100, 1),
                         round(float(np.max(ct)) * 100, 1), round(float(moving[-1, 0] - moving[0, 0]), 1)))
        rows.append(f"| A* leg {i + 1} | path {length:.2f} m, driven {driven:.2f} m, cross-track mean "
                    f"{100 * np.mean(ct):.1f} cm, max {100 * np.max(ct):.1f} cm, {moving[-1, 0] - moving[0, 0]:.0f} s |")
    axes[0].set_ylabel("cross-track error (cm)")
    axes[0].set_title("Path following: distance of the robot from its A* path", color=INK, loc="left")
    axes[0].legend(fontsize=8)
    cmds = np.array([(t, *m.data[:3]) for t, m in d.get("/base_commands", []) if in_run(t)]).reshape(-1, 4)
    if len(cmds):
        axes[1].plot(rel(cmds[:, 0]), 100 * np.hypot(cmds[:, 1], cmds[:, 2]), color=PATH_C, lw=1.2, label="speed (cm/s)")
        axes[1].plot(rel(cmds[:, 0]), cmds[:, 3], color=EKF_C, lw=1.0, label="turn (deg/s)")
    axes[1].set_xlabel("time from the request (s)")
    axes[1].set_title("Base commands (waypoint follower, turn and creep)", color=INK, loc="left")
    axes[1].legend(fontsize=8)
    shade_states(axes, changes, rel)
    fig.tight_layout()
    fig.savefig(out / "3_path_tracking.png")
    plt.close(fig)

    # ---------- 4 mission timeline ----------
    fig, ax = plt.subplots(figsize=(12, 3.2))
    run_changes = [c for c in changes if t0 - 1 <= c[0] <= end + 1]
    for i, (t, s, detail) in enumerate(run_changes):
        t_next = run_changes[i + 1][0] if i + 1 < len(run_changes) else t + 2
        ax.barh(0, rel(t_next) - rel(t), left=rel(t), color=STATE_C.get(s, MUTED), edgecolor="white", height=0.6)
        if rel(t_next) - rel(t) > 4:
            ax.text(rel(t) + 0.5, 0, s.replace("_", " ").title(), va="center", fontsize=8, color="white")
    if plans:
        plan_t = rel(plans[0][0])
        ax.barh(0.75, plan_t, left=0, color="#566573", height=0.35)
        ax.text(0.5, 0.75, f"LLM plan {plan_t:.1f} s", va="center", fontsize=8, color="white")
        steps = " -> ".join(f"{s.skill}({s.target.replace('_cuboid', '')})" for s in plans[0][1].steps)
        ax.set_title(f'"{requests[0][1].data if requests else ""}"\nplan: {steps}', color=INK, loc="left", fontsize=10)
        rows.insert(0, f"| LLM plan ({plans[0][1].planner}, {plans[0][1].replans} re-plans) | {steps}; {plan_t:.1f} s |")
    ax.set_yticks([])
    ax.set_xlabel("time from the request (s)")
    ax.legend(handles=[Patch(color=c, label=k.replace("_", " ").title()) for k, c in STATE_C.items()
                       if any(s == k for _, s, _ in run_changes)], ncol=8, fontsize=8, loc="upper center",
              bbox_to_anchor=(0.5, -0.35), frameon=False)
    fig.tight_layout()
    fig.savefig(out / "4_mission.png")
    plt.close(fig)
    final = [c for c in run_changes if c[1] in ("DONE", "FAILED")]
    rows.insert(1, f"| Mission result | {final[0][1] if final else 'unknown'} in {rel(end):.0f} s |")

    # ---------- 5 arm ----------
    state = np.array([(t, *m.data) for t, m in d.get("/arm_state", []) if in_run(t)]).reshape(-1, 7)
    command = np.array([(t, *m.data) for t, m in d.get("/arm_commands", []) if in_run(t)]).reshape(-1, 7)
    fig, axes = plt.subplots(2, 1, figsize=(11, 6.5), sharex=True)
    names = ["pan (motor 1)", "shoulder lift", "elbow", "wrist flex", "wrist roll"]
    for j, name in enumerate(names):
        if len(state):
            axes[0].plot(rel(state[:, 0]), state[:, j + 1], lw=1.3, label=name)
    axes[0].set_ylabel("joint angle (deg)")
    axes[0].set_title("Arm joints (ACT picks, drop: pan 90 deg + open)", color=INK, loc="left")
    axes[0].legend(ncol=5, fontsize=8)
    if len(command):
        axes[1].plot(rel(command[:, 0]), command[:, 6], color=MUTED, lw=1.2, label="gripper command")
    if len(state):
        axes[1].plot(rel(state[:, 0]), state[:, 6], color=PATH_C, lw=1.8, label="gripper reading")
    axes[1].axhline(14.0, color=TRACK_C, ls=":", lw=1)
    axes[1].text(0.2, 14.3, "closed on nothing (~14 %)", color=TRACK_C, fontsize=8)
    axes[1].set_ylabel("gripper (%)")
    axes[1].set_xlabel("time from the request (s)")
    axes[1].legend(fontsize=8)
    shade_states(axes, changes, rel)
    fig.tight_layout()
    fig.savefig(out / "5_arm.png")
    plt.close(fig)

    tries = [c for c in changes if c[0] >= t0 and "ACT" in c[2]]
    picks = [c for c in d.get("/rosout", []) if "ACT:" in c[1].msg and in_run(c[0])]
    fails = [c for c in d.get("/rosout", []) if "missed" in c[1].msg and in_run(c[0])]
    if picks:
        rows.append(f"| ACT pick tries | {len(picks)} run, {len(picks) - len(fails)} picked |")
    drops = [c for c in d.get("/rosout", []) if c[1].msg.startswith("dropped") and in_run(c[0])]
    if drops:
        rows.append(f"| Drops | {len(drops)}: " + "; ".join(c[1].msg for c in drops) + " |")
    with open(out / "path_legs.csv", "w", newline="") as f:
        csv.writer(f).writerows([("leg", "path_m", "driven_m", "cross_track_mean_cm", "cross_track_max_cm", "time_s")]
                                + leg_rows)
    with open(out / "mission_states.csv", "w", newline="") as f:
        csv.writer(f).writerows([("t_s", "state", "detail")] + [(round(rel(t), 2), s, dt) for t, s, dt in run_changes])
    (out / "summary.md").write_text("# Run summary\n\n| What | Result |\n|---|---|\n" + "\n".join(rows) + "\n")
    print((out / "summary.md").read_text())
    print("figures:", ", ".join(sorted(p.name for p in out.glob("*.png"))))


def shade_states(axes, changes, rel):
    """Light background bands for the pick and place phases."""
    for i, (t, s, _) in enumerate(changes):
        if s in ("PICK", "PLACE") and i + 1 < len(changes):
            for ax in axes:
                ax.axvspan(rel(t), rel(changes[i + 1][0]), color=STATE_C[s], alpha=0.08, lw=0)


if __name__ == "__main__":
    main()
