"""Simulation vs real robot, Assignment 04 style: the same measures computed on the simulator runs and on the
real runs of 2026-12-10. One figure per measure, simulation left, real right.

    python3 experiments/sim_vs_real_figures.py      # ROS sourced; writes ~/roomrunner_data/presentation/fig

Ground truth: the simulator's true pose. Real robot: the overhead camera's view of the robot's body (only while the
robot stands still with the arm folded, and not in the 3 s after a re-seed from that same view).
"""
import csv
import math
from pathlib import Path

import numpy as np

import presentation_figures as pf
from presentation_figures import BLUE, GREEN, INK, MUTED, ORANGE, RUNS, VIOLET, plt, read, save, yaw_of

DATA = pf.DATA
A4 = Path(__file__).resolve().parents[1] / "assignment_04/data"
TRACK = Path.home() / "roomrunner_data/tracking"
CAM_X, CAM_Z, PITCH = 0.132, 0.043, 0.1676          # robot.yaml camera_link: lens ahead, height, tilt up


def real_runs():
    """(label, bag) of the real runs with the overhead reference."""
    return [("3-mission run", RUNS / "run_20261210_door/bag"), ("drop mission", RUNS / "run_20261210_final/bag")]


def marker_in_map(robot_xy, yaw, cam_point):
    """A marker's position in the map from its camera-frame position (x right, y down, z ahead) and the robot pose."""
    x, y, z = cam_point
    fwd, left, up = z, -x, -y                         # camera_link axes
    c, s = math.cos(-PITCH), math.sin(-PITCH)         # camera tilted up by PITCH
    bx, bz = c * fwd + s * up + CAM_X, -s * fwd + c * up + CAM_Z
    by = left
    return (robot_xy[0] + math.cos(yaw) * bx - math.sin(yaw) * by,
            robot_xy[1] + math.sin(yaw) * bx + math.cos(yaw) * by, bz)


def real_reference(bag):
    """Overhead sightings usable as reference, with the EKF pose at that time, and the markers seen within 1 s."""
    d = read(bag, ["/robot_pose", "/overhead_robot_body", "/detected_markers", "/base_commands", "/arm_state",
                   "/initialpose"])
    pose = np.array([(t, m.pose.position.x, m.pose.position.y, yaw_of(m.pose.orientation)) for t, m in d["/robot_pose"]])
    arm = np.array([(t, *m.data[:3]) for t, m in d["/arm_state"]]).reshape(-1, 4)
    moving = [t for t, m in d["/base_commands"] if any(abs(v) > 1e-6 for v in m.data)]
    seeds = [t for t, _ in d["/initialpose"]]
    out = []
    for tb, b in d["/overhead_robot_body"]:
        if any(abs(tb - tm) < 2.0 for tm in moving) or any(abs(tb - ts) < 3.0 for ts in seeds):
            continue
        if len(arm):
            j = min(np.searchsorted(arm[:, 0], tb), len(arm) - 1)
            if abs(arm[j, 2] + 97) > 8 or abs(arm[j, 3] - 94) > 8:
                continue
        i = np.searchsorted(pose[:, 0], tb)
        if i == 0 or i >= len(pose):
            continue
        seen = [(k.id, (k.pose.position.x, k.pose.position.y, k.pose.position.z))
                for tm, m in d["/detected_markers"] if abs(tm - tb) <= 1.0 for k in m.markers if k.id in pf.MARKERS]
        out.append((tb, (b.pose.position.x, b.pose.position.y), pose[i, 1:], seen))
    return out


def main():
    pf.OUT.mkdir(parents=True, exist_ok=True)
    refs = {label: real_reference(bag) for label, bag in real_runs()}

    # ---- calibration (current values) ----
    fig, (a, b) = plt.subplots(1, 2, figsize=(14, 5.4), gridspec_kw={"width_ratios": [1, 1.1]})
    a.bar(["robot front camera\n(30 boards)", "overhead phone\n(36 boards)"], [0.18, 0.26], color=[BLUE, VIOLET], width=0.5)
    for i, v in enumerate([0.18, 0.26]):
        a.text(i, v + 0.008, f"{v:.2f} px", ha="center", color=INK)
    a.set_ylim(0, 0.33)
    a.set_ylabel("RMS reprojection error (px)")
    a.set_title("Lens calibration (Zhang)", loc="left", color=INK)
    tags = ["tag 30", "tag 31", "tag 32", "tag 33"]
    b.bar(tags, [5.6, 6.6, 6.1, 5.2], color=VIOLET, width=0.5, label="camera-pose fit (34 px)")
    b.axhline(0.0, color=GREEN, lw=3, label="floor homography: exact at the tags")
    b.set_ylabel("floor tag error (cm)")
    b.set_ylim(0, 8.5)
    b.set_title("Overhead floor calibration (4 taped tags)", loc="left", color=INK)
    b.legend(loc="upper right", fontsize=13)
    save(fig, "calibration.png")

    # ---- localization error over time ----
    fig, (a, b) = plt.subplots(1, 2, figsize=(16, 5.6), sharey=True)
    rows = list(csv.DictReader(open(DATA / "e1_timeseries_tuned.csv")))
    run = [r for r in rows if r["route"] == "sim_loop" and r["run"] == "1"]
    t = np.array([float(r["t"]) for r in run])
    sim_rmse = {}
    for k, colour, name in (("odom", MUTED, "odometry"), ("pf", ORANGE, "particle filter"), ("ekf", BLUE, "EKF")):
        e = np.array([math.hypot(float(r[f"{k}_x"]) - float(r["true_x"]), float(r[f"{k}_y"]) - float(r["true_y"]))
                      for r in run])
        all_e = np.array([math.hypot(float(r[f"{k}_x"]) - float(r["true_x"]), float(r[f"{k}_y"]) - float(r["true_y"]))
                          for r in rows])
        sim_rmse[k] = 100 * math.sqrt(np.mean(all_e ** 2))
        a.plot(t, 100 * e, color=colour, lw=1.6, label=f"{name} (RMSE {sim_rmse[k]:.1f} cm, all runs)")
    a.set_xlabel("time (s)")
    a.set_ylabel("position error (cm)")
    a.set_title("Simulation: error vs ground truth (sim_loop route)", loc="left", color=INK)
    a.legend(fontsize=12, loc="upper left")
    real_all = []
    for (label, ref), colour in zip(refs.items(), (GREEN, BLUE)):
        if not ref:
            continue
        t0 = ref[0][0]
        e = np.array([math.hypot(p[0] - bxy[0], p[1] - bxy[1]) for _, bxy, p, _ in ref])
        real_all += list(e)
        b.plot([r[0] - t0 for r in ref], 100 * e, "o-", ms=5, lw=1, color=colour,
               label=f"{label}: RMSE {100 * math.sqrt(np.mean(e ** 2)):.1f} cm (n={len(e)})")
    b.set_xlabel("time from the first sighting (s)")
    b.set_title("Real robot: EKF vs overhead camera", loc="left", color=INK)
    b.legend(fontsize=12, loc="upper left")
    save(fig, "sim_real_localization.png")
    real_rmse = 100 * math.sqrt(np.mean(np.square(real_all)))

    # ---- marker consistency (Assignment 04): detected marker position vs its map position, against range ----
    fig, (a, b) = plt.subplots(1, 2, figsize=(16, 5.6), sharey=True)
    sim = list(csv.DictReader(open(A4 / "a4_l2_sim/marker_errors.csv")))
    sr = np.array([float(r["range"]) for r in sim])
    se = 100 * np.array([float(r["error_xy"]) for r in sim])
    a.scatter(sr, se, s=8, alpha=0.35, color=BLUE)
    a.set_xlabel("marker range (m)")
    a.set_ylabel("detected vs mapped position (cm)")
    a.set_title(f"Simulation (A04 world): median {np.median(se):.1f} cm, n={len(se)}", loc="left", color=INK)
    real = []
    for ref in refs.values():
        for _, bxy, p, seen in ref:
            for mid, cam in seen:
                mx, my, _ = marker_in_map(bxy, p[2], cam)
                real.append((math.sqrt(sum(v * v for v in cam)), 100 * math.hypot(mx - pf.MARKERS[mid][0],
                                                                                   my - pf.MARKERS[mid][1]), mid))
    real = np.array(real)
    colours = {1: ORANGE, 2: BLUE, 4: VIOLET, 7: GREEN}
    for mid in sorted({int(m) for m in real[:, 2]}):
        sel = real[real[:, 2] == mid]
        b.scatter(sel[:, 0], sel[:, 1], s=12, alpha=0.5, color=colours.get(mid, MUTED),
                  label=f"marker {mid}: median {np.median(sel[:, 1]):.1f} cm (n={len(sel)})")
    b.set_xlabel("marker range (m)")
    b.set_title(f"Real robot: median {np.median(real[:, 1]):.1f} cm, n={len(real)}", loc="left", color=INK)
    b.legend(fontsize=12, loc="upper left")
    save(fig, "sim_real_markers.png")

    # ---- path following ----
    def cross_track_real():
        out = []
        for label, bag in real_runs():
            d = read(bag, ["/robot_pose", "/planned_path"])
            pose = np.array([(t, m.pose.position.x, m.pose.position.y) for t, m in d["/robot_pose"]])
            paths = [(t, np.array([(q.pose.position.x, q.pose.position.y) for q in m.poses]))
                     for t, m in d["/planned_path"] if len(m.poses) > 1]
            for i, (tp, p) in enumerate(paths):
                if np.sum(np.hypot(np.diff(p[:, 0]), np.diff(p[:, 1]))) < 0.3:
                    continue
                t_end = paths[i + 1][0] if i + 1 < len(paths) else tp + 40
                seg = pose[(pose[:, 0] >= tp) & (pose[:, 0] <= t_end)]
                if len(seg) < 3:
                    continue
                seg = seg[1:][np.hypot(np.diff(seg[:, 1]), np.diff(seg[:, 2])) > 0.002]
                for q in seg[:, 1:]:
                    out.append(min(float(np.linalg.norm(q - (a0 + np.clip(np.dot(q - a0, b0 - a0) / max(np.dot(b0 - a0, b0 - a0), 1e-9), 0, 1) * (b0 - a0))))
                                   for a0, b0 in zip(p[:-1], p[1:])))
        return 100 * np.array(out)
    real_ct = cross_track_real()
    sims = {}
    for f, name in (("sim_u_lane_holonomic", "U-lane"), ("sim_figure_eight_holonomic", "figure eight")):
        r = list(csv.DictReader(open(TRACK / f"{f}.csv")))
        sims[name] = 100 * np.abs([float(x["true_error"]) for x in r if x["true_error"]])
    fig, ax = plt.subplots(figsize=(12, 5.6))
    groups = [(f"simulation\n{n}", v, BLUE) for n, v in sims.items()] + [("real robot\nA* legs (9)", real_ct, GREEN)]
    bp = ax.boxplot([g[1] for g in groups], patch_artist=True, widths=0.5, showfliers=False,
                    medianprops={"color": INK})
    for patch, g in zip(bp["boxes"], groups):
        patch.set_facecolor(g[2])
        patch.set_alpha(0.55)
    ax.set_xticks(range(1, len(groups) + 1), [f"{g[0]}\nmean {np.mean(g[1]):.1f} cm" for g in groups])
    ax.set_ylabel("cross-track error e (cm)")
    ax.set_title("Path following, holonomic waypoint follower: simulation vs real", loc="left", color=INK)
    save(fig, "sim_real_tracking.png")

    # ---- stop distance at the pick ----
    sim_stop = []
    for f in ("sim_missions_clearance.csv",):
        for r in csv.DictReader(open(DATA / f)):
            for part in r["stop_distance"].split(";"):
                part = part.strip()
                if part and "cuboid" in part:
                    sim_stop.append(float(part.split()[-2]))
    real_stop = [25.7, 25.9, 26.2]          # front camera at the pick, after the creep (logs of the 3 door-closed picks)
    fig, ax = plt.subplots(figsize=(11, 5.2))
    ax.scatter(np.full(len(sim_stop), 0) + np.random.default_rng(0).uniform(-0.08, 0.08, len(sim_stop)), sim_stop,
               s=90, color=BLUE, label="simulation: A* stop (target 22 cm)")
    ax.scatter(np.full(len(real_stop), 1) + np.random.default_rng(1).uniform(-0.08, 0.08, len(real_stop)), real_stop,
               s=90, color=GREEN, label="real: after turn + creep (target 25.5 cm)")
    ax.axhspan(17, 30, color=GREEN, alpha=0.07)
    ax.text(1.35, 29.3, "ACT trained range 17-30 cm", color=GREEN, ha="right", fontsize=13)
    ax.set_xticks([0, 1], [f"simulation (n={len(sim_stop)})", f"real robot (n={len(real_stop)})"])
    ax.set_xlim(-0.5, 1.5)
    ax.set_ylim(15, 31)
    ax.set_ylabel("cube distance from the base centre (cm)")
    ax.set_title("Where the base stops before a pick", loc="left", color=INK)
    ax.legend(loc="lower center", fontsize=12)
    save(fig, "sim_real_stop.png")
    print(f"sim EKF RMSE {sim_rmse['ekf']:.1f} cm, PF {sim_rmse['pf']:.1f}, odom {sim_rmse['odom']:.1f}; "
          f"real EKF RMSE {real_rmse:.1f} cm; real cross-track mean {np.mean(real_ct):.1f} cm; "
          f"marker consistency sim median {np.median(se):.1f} cm, real {np.median(real[:, 1]):.1f} cm")


if __name__ == "__main__":
    main()
