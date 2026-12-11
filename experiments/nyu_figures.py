"""The presentation figures in NYU violet, plus the imitation-learning figures.

    python3 experiments/nyu_figures.py              # all figures (needs the run bags, like presentation_figures.py)
    python3 experiments/nyu_figures.py --only il    # just the imitation-learning ones (needs act_eval.npz)

Re-uses presentation_figures.py and sim_vs_real_figures.py with a different palette; writes to
~/roomrunner_data/presentation/fig_nyu. The imitation-learning figures read act_eval.npz from
act_offline_eval.py.
"""
import argparse
from pathlib import Path

import numpy as np

import presentation_figures as pf

INK, MUTED, GRID, BG = "#2B0A3D", "#6B5B78", "#E6DEEC", "#FFFFFF"
VIOLET, ULTRA, LIGHT, GOLD, TEAL, RED = "#57068C", "#8900E1", "#B58FD0", "#E0A526", "#2C8C83", "#C0392B"
OUT = Path.home() / "roomrunner_data/presentation/fig_nyu"
EVAL = Path.home() / "roomrunner_data/presentation/act_eval/act_eval.npz"
# act_offline_eval.py was run with --per-colour 5 --every 60: 15 demonstrations
JOINTS = ["shoulder pan", "shoulder lift", "elbow flex", "wrist flex", "wrist roll", "gripper"]
JOINT_COLOURS = [VIOLET, ULTRA, LIGHT, GOLD, TEAL, RED]

# the shared module's palette -> NYU (set before sim_vs_real_figures copies the names)
pf.INK, pf.MUTED, pf.GRID, pf.BG = INK, MUTED, GRID, BG
pf.BLUE, pf.GREEN, pf.ORANGE, pf.RED, pf.VIOLET = VIOLET, TEAL, GOLD, RED, ULTRA
pf.OUT = OUT
plt = pf.plt
plt.rcParams.update({"axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
                     "grid.color": GRID, "figure.facecolor": BG, "axes.facecolor": BG, "savefig.facecolor": BG,
                     "text.color": INK})
import sim_vs_real_figures as svr  # noqa: E402  (after the palette change)


def imitation_figures():
    d = np.load(EVAL)
    errors, colours, fps = d["errors"], d["colours"], float(d["fps"])
    print(f"{len(errors)} chunks from {len(set(colours))} colours; median prediction {np.median(d['latency']):.2f} s")

    # dataset: demonstrations per cube colour
    lengths, ep_col = d["episode_lengths"], d["episode_colours"]
    names = ["violet", "red", "yellow"]
    counts = [int(np.sum(ep_col == c)) for c in names]
    minutes = [float(np.sum(lengths[ep_col == c])) / fps / 60 for c in names]
    fig, ax = plt.subplots(figsize=(6.4, 6.6))
    ax.bar(names, counts, color=[VIOLET, RED, GOLD], width=0.55)
    for i, c in enumerate(counts):
        ax.text(i, c + 2, f"{c} episodes\n{minutes[i]:.0f} min", ha="center", color=INK)
    ax.set_ylim(0, max(counts) * 1.3)
    ax.set_ylabel("teleoperated demonstrations")
    ax.set_title(f"Training data: {len(lengths)} demos,\n{int(lengths.sum()):,} frames at {fps:.0f} fps",
                 loc="left", color=INK)
    pf.save(fig, "il_dataset.png")

    # predicted vs recorded joints for one demonstration, played as on the robot (100-step chunks)
    pred, true = d["example_pred"], d["example_true"]
    t = np.arange(len(true)) / fps
    fig, axes = plt.subplots(2, 3, figsize=(15, 7), sharex=True)
    for j, ax in enumerate(axes.flat):
        ax.plot(t, true[:, j], color=MUTED, lw=2.5, label="recorded (operator)")
        ax.plot(t, pred[:len(t), j], color=VIOLET, lw=2, ls="--", label="ACT prediction")
        for c in np.arange(0, t[-1], 100 / fps):
            ax.axvline(c, color=GRID, lw=1, zorder=0)
        ax.set_title(JOINTS[j], loc="left", fontsize=15, color=INK)
        ax.set_ylabel("%" if j == 5 else "deg")
    for ax in axes[1]:
        ax.set_xlabel("time (s)")
    axes[0, 0].legend(loc="best", fontsize=12)
    fig.suptitle(f"Predicted vs recorded joints, {d['example_colour']} demonstration "
                 f"(new chunk every {100 / fps:.1f} s, grey lines)", x=0.01, ha="left", color=INK, fontsize=17)
    pf.save(fig, "il_trajectory.png")

    # error along the action chunk (how far ahead the policy predicts)
    k = np.arange(errors.shape[1]) / fps
    fig, ax = plt.subplots(figsize=(11, 5.6))
    for j in range(6):
        ax.plot(k, np.nanmean(errors[:, :, j], axis=0), color=JOINT_COLOURS[j], lw=2.5, label=JOINTS[j])
    ax.set_xlabel("time ahead within the predicted chunk (s)")
    ax.set_ylabel("mean |predicted - recorded| (deg, gripper %)")
    ax.set_title(f"Error along the 100-action chunk ({len(errors)} predictions, 15 demonstrations)",
                 loc="left", color=INK)
    ax.legend(ncol=3, fontsize=12)
    pf.save(fig, "il_chunk_error.png")

    # per-joint error by cube colour
    fig, ax = plt.subplots(figsize=(12, 5.6))
    x = np.arange(6)
    for i, (c, col) in enumerate(zip(names, [VIOLET, RED, GOLD])):
        m = np.nanmean(errors[colours == c], axis=(0, 1))
        ax.bar(x + (i - 1) * 0.26, m, 0.26, color=col, label=c)
    overall = np.nanmean(errors, axis=(0, 1))
    for j in range(6):
        ax.text(j, overall[j] * 1.0 + 0.25 + max(np.nanmean(errors[colours == c], axis=(0, 1))[j] for c in names) - overall[j],
                f"{overall[j]:.1f}", ha="center", color=INK, fontsize=13)
    ax.set_xticks(x, JOINTS)
    ax.set_ylabel("mean |error| over the chunk (deg, gripper %)")
    ax.set_title("Per-joint error by cube colour (number = all colours)", loc="left", color=INK)
    ax.legend(title="cube")
    pf.save(fig, "il_joint_error.png")

    # real robot: picks per try as the deployment was fixed (tallies from the 12-10 run logs)
    stages = [("as first\ndeployed", 1, 42), ("full trained\nlength", 1, 13), ("paced like\ntraining", 2, 21),
              ("+ room as in\ntraining", 4, 15)]          # door closed: 22:21 session 3/9 + drop mission 1/6
    fig, ax = plt.subplots(figsize=(6.4, 6.2))
    rate = [100 * s / n for _, s, n in stages]
    ax.bar([s[0] for s in stages], rate, color=[LIGHT, LIGHT, ULTRA, VIOLET], width=0.55)
    for i, (_, s, n) in enumerate(stages):
        ax.text(i, rate[i] + 0.8, f"{s}/{n} ({rate[i]:.0f} %)", ha="center", color=INK)
    ax.set_ylabel("picks per ACT try (%)")
    ax.set_ylim(0, 32)
    ax.set_title("Real robot: pick success per try", loc="left", color=INK)
    pf.save(fig, "il_real_success.png")


# offline action replay per checkpoint, mean |error| per joint (from the training team's evaluation:
# 72 observations across 24 training episodes)
CHECKPOINTS = {"200k": [0.7929078, 2.4099736, 2.1510047, 1.6554835, 1.2676624, 0.383071701],
               "235k (deployed)": [0.6391049, 2.4115754, 2.0787783, 1.7029117, 1.3015018, 0.319274045]}


def offline_figure():
    """Predicted vs recorded joints for one demonstration, and the per-joint error of two checkpoints."""
    d = np.load(EVAL)
    pred, true, fps = d["example_pred"], d["example_true"], float(d["fps"])
    t = np.arange(len(true)) / fps
    plt.rcParams.update({"font.size": 17, "axes.titlesize": 19, "axes.labelsize": 17})
    fig = plt.figure(figsize=(13, 7.4))
    grid = fig.add_gridspec(2, 3, height_ratios=[1, 1.05], hspace=0.6, wspace=0.3)
    for k, j in enumerate((1, 2, 5)):
        ax = fig.add_subplot(grid[0, k])
        ax.plot(t, true[:, j], color=MUTED, lw=2.6, label="recorded (operator)")
        ax.plot(t, pred[:len(t), j], color=ULTRA, lw=2.2, ls="--", label="ACT prediction")
        ax.set_title(JOINTS[j], loc="left", color=INK)
        ax.set_xlabel("time (s)")
        ax.set_ylabel("%" if j == 5 else "deg")
        if k == 0:
            fig.legend(*ax.get_legend_handles_labels(), loc="upper right", ncol=2, fontsize=15)
    ax = fig.add_subplot(grid[1, :])
    x = np.arange(6)
    for i, (name, vals) in enumerate(CHECKPOINTS.items()):
        ax.bar(x + (i - 0.5) * 0.38, vals, 0.38, color=[LIGHT, VIOLET][i], label=f"{name} checkpoint")
    for j, v in enumerate(CHECKPOINTS["235k (deployed)"]):
        ax.text(j + 0.19, v + 0.05, f"{v:.2f}", ha="center", color=INK, fontsize=15)
    ax.set_xticks(x, JOINTS)
    ax.set_ylim(0, 2.9)
    ax.set_ylabel("mean |error|")
    ax.set_title("Per-joint error (deg, gripper %) on recorded demos: 200k vs 235k training updates", loc="left", color=INK)
    ax.legend(fontsize=14, ncol=2, loc="upper right")
    fig.suptitle("Offline: the policy reproduces the demonstrations", x=0.01, y=0.99, ha="left", color=INK, fontsize=18)
    fig.subplots_adjust(left=0.08, right=0.98, top=0.87, bottom=0.08)
    fig.savefig(OUT / "il_offline.png")
    plt.close(fig)
    print("wrote il_offline.png")


SIM_BAG = Path.home() / "roomrunner_data/sim_runs/violet_tray_bag/bag"


def grid_image(msg):
    """Occupancy grid -> (RGB image, extent) in light violet / dark."""
    i = msg.info
    g = np.array(msg.data, np.int8).reshape(i.height, i.width)
    img = np.ones(g.shape + (3,))
    img[g < 0] = (0.93, 0.91, 0.95)
    img[g >= 50] = (0.36, 0.30, 0.42)
    return img, (i.origin.position.x, i.origin.position.x + i.width * i.resolution,
                 i.origin.position.y, i.origin.position.y + i.height * i.resolution)


def to_path(d, t0=-np.inf, t1=np.inf):
    return [(t, np.array([(q.pose.position.x, q.pose.position.y) for q in m.poses]))
            for t, m in d.get("/planned_path", []) if t0 <= t <= t1 and len(m.poses) > 1]


def poses(d, topic, t0=-np.inf, t1=np.inf):
    return np.array([(t, m.pose.position.x, m.pose.position.y) for t, m in d.get(topic, []) if t0 <= t <= t1])


def navigating(d, track):
    """Only the track points while the mission state is NAVIGATE (not the final approach, turn or pick)."""
    st = [(t, m.state) for t, m in d.get("/mission_status", [])]
    if not st:
        return track
    times = np.array([t for t, _ in st])
    nav = np.array([x == "NAVIGATE" for _, x in st])
    i = np.clip(np.searchsorted(times, track[:, 0]) - 1, 0, len(st) - 1)
    return track[nav[i]]


def cross_track(track, paths):
    """Distance (m) of each track point to the A* path that was active at that time."""
    out = []
    for k, (tp, p) in enumerate(paths):
        tn = paths[k + 1][0] if k + 1 < len(paths) else np.inf
        for t, x, y in track[(track[:, 0] >= tp) & (track[:, 0] < tn)]:
            a, b = p[:-1], p[1:]
            ab = b - a
            u = np.clip(((np.array([x, y]) - a) * ab).sum(1) / np.maximum((ab * ab).sum(1), 1e-9), 0, 1)
            dist = np.linalg.norm(a + u[:, None] * ab - [x, y], axis=1).min()
            if dist < 0.5:                                   # beyond that the robot is aligning/picking, not following
                out.append(dist)
    return np.array(out)


def sim_window(d):
    """Start and end of the simulated run before the leg home (home in places.yaml is the real room's, which
    the simulated room cannot reach)."""
    end = next((t for t, m in d.get("/mission_status", []) if "to home" in m.detail), np.inf)
    return -np.inf, end - 1.0                                # the home plan is published with that status


DAY = "2026-12-10 "
# the last 5 real missions (prompt logs): number, label, recording, start, end, ACT tries, picks, door
LAST5 = [("1", "violet → home", "run_20261210_demo", "22:00:58", "22:03:56", 5, 1, "open"),
         ("2", "violet (no pick)", "run_20261210_demo2", "22:08:41", "22:13:08", 9, 0, "open"),
         ("3", "violet → home", "run_20261210_door", "22:21:41", "22:23:23", 2, 1, "closed"),
         ("4", "yellow → red", "run_20261210_door", "22:24:24", "22:26:56", 4, 1, "closed"),
         ("5", "violet → drop at red → home", "run_20261210_final", "22:49:23", "22:53:15", 6, 1, "closed")]


def clock(hms):
    import time as _time
    return _time.mktime(_time.strptime(DAY + hms, "%Y-%m-%d %H:%M:%S"))


_bags = {}


def bag(run):
    if run not in _bags:
        _bags[run] = pf.read(pf.RUNS / run / "bag", ["/robot_pose", "/planned_path", "/overhead_robot_body",
                                                     "/detected_markers", "/room_map", "/mission_status",
                                                     "/base_commands"])
    return _bags[run]


def last_path_per_leg(paths):
    """Keep the last A* plan to each goal (earlier plans to the same goal were replaced while driving)."""
    keep = []
    for k, (t, p) in enumerate(paths):
        nxt = paths[k + 1][1] if k + 1 < len(paths) else None
        if nxt is None or np.linalg.norm(nxt[-1] - p[-1]) > 0.05:
            keep.append((t, p))
    return keep


def real_sightings():
    """Last 5 runs: overhead-camera sightings of the robot standing still vs the EKF pose, with the markers in view
    (the overhead frame comes every 10 s over Wi-Fi, so only still moments compare like with like)."""
    rows = []
    for k, _, run, a, b, *_ in LAST5:
        d = bag(run)
        pose = poses(d, "/robot_pose")
        mk = [(t, {q.id for q in m.markers}) for t, m in d["/detected_markers"]]
        mt = np.array([t for t, _ in mk])
        for t, m in d["/overhead_robot_body"]:
            if not clock(a) <= t <= clock(b):
                continue
            i = np.searchsorted(pose[:, 0], t)
            if not (0 < i < len(pose)):
                continue
            j0 = np.searchsorted(pose[:, 0], t - 3)
            if np.hypot(*(pose[i, 1:3] - pose[j0, 1:3])) > 0.02:
                continue
            k0, k1 = np.searchsorted(mt, [t - 2, t])
            ids = set().union(*[s for _, s in mk[k0:k1]]) - {17} if k1 > k0 else set()
            rows.append((k, t, pose[i, 1], pose[i, 2], m.pose.position.x, m.pose.position.y, ids))
    return rows


def real_cross_track():
    """Distance (m) of the EKF pose from the active A* path, all legs of the last 5 runs; and per run."""
    per = {}
    for k, _, run, a, b, *_ in LAST5:
        d = bag(run)
        pose = poses(d, "/robot_pose", clock(a), clock(b))
        per[k] = cross_track(navigating(d, pose), to_path(d, clock(a), clock(b)))
    return per


def localization_figure():
    """EKF vs reference: simulation (ground truth) vs the last 5 real runs (overhead camera, robot still)."""
    sim = pf.read(SIM_BAG, ["/true_pose", "/robot_pose", "/mission_status"])
    w0, w1 = sim_window(sim)
    true, est = poses(sim, "/true_pose", w0, w1), poses(sim, "/robot_pose", w0, w1)
    ex, ey = np.interp(true[:, 0], est[:, 0], est[:, 1]), np.interp(true[:, 0], est[:, 0], est[:, 2])
    err = 100 * np.hypot(ex - true[:, 1], ey - true[:, 2])
    rows = real_sightings()
    real = np.array([100 * np.hypot(r[4] - r[2], r[5] - r[3]) for r in rows])
    rms = lambda v: np.sqrt(np.mean(np.square(v)))
    fig, c = plt.subplots(figsize=(8.2, 8.0))
    # real: where the overhead camera saw the robot, relative to the EKF, at each stop
    cols = {"1": VIOLET, "2": TEAL, "3": LIGHT, "4": GOLD, "5": RED}
    for ring in (5, 10, 15):
        c.add_patch(plt.Circle((0, 0), ring, fill=False, color=MUTED, lw=1, ls=":"))
        c.text(ring * 0.71 + 0.3, ring * 0.71 + 0.3, f"{ring} cm", color=MUTED, fontsize=12)
    off = np.array([(100 * (r[4] - r[2]), 100 * (r[5] - r[3])) for r in rows])
    for k in cols:
        sel = np.array([r[0] == k for r in rows])
        if sel.any():
            c.plot(off[sel, 0], off[sel, 1], "o", color=cols[k], ms=9, mec=INK, mew=0.5, label=f"run {k}")
    c.plot(0, 0, "+", color=INK, ms=16, mew=2.5)
    mean = off.mean(0)
    c.annotate("", mean, (0, 0), arrowprops=dict(arrowstyle="-|>", color=INK, lw=2.2))
    c.text(19.5, 19.5, f"mean offset {np.hypot(*mean):.1f} cm (arrow)\nruns 1–2 see M4\nrun 5 sees M2", color=INK,
           fontsize=12, ha="right", va="top")
    c.set_aspect("equal"); c.set_xlim(-20, 20); c.set_ylim(-20, 20)
    c.set_xlabel("overhead − EKF, x (cm)"); c.set_ylabel("overhead − EKF, y (cm)")
    c.legend(fontsize=12, loc="lower left", frameon=True, ncol=2, handletextpad=0.2, columnspacing=0.6)
    c.set_title(f"Real robot, last 5 runs: overhead camera vs EKF ({len(rows)} stops)", loc="left", color=INK, fontsize=17)
    fig.savefig(OUT / "loc_sim_vs_real.png", bbox_inches="tight")
    plt.close(fig)
    print("wrote loc_sim_vs_real.png: sim median %.1f RMSE %.1f; real median %.1f RMSE %.1f (n=%d)"
          % (np.median(err), rms(err), np.median(real), rms(real), len(real)))


def path_figure():
    """A* planned path vs the driven path: simulation (true pose) vs a real run (EKF pose)."""
    sim = pf.read(SIM_BAG, ["/true_pose", "/robot_pose", "/planned_path", "/occupancy_grid", "/mission_status"])
    s0, s1 = sim_window(sim)
    door = bag("run_20261210_door")
    r0, r1 = clock("22:21:41"), clock("22:23:25")
    fig, axes = plt.subplots(1, 2, figsize=(15, 7.0), gridspec_kw={"width_ratios": [1.2, 1]})
    for ax, d, grid_topic, truth, t0, t1, title in (
            (axes[0], sim, "/occupancy_grid", "/true_pose", s0, s1, "Simulation: violet → tray (true pose)"),
            (axes[1], door, "/room_map", "/robot_pose", r0, r1, "Real robot, run 3: violet → home (EKF pose)")):
        img, ext = grid_image(d[grid_topic][-1][1])
        ax.imshow(img, origin="lower", extent=ext, interpolation="nearest")
        paths = last_path_per_leg(to_path(d, t0, t1))
        for k, (_, p) in enumerate(paths):
            ax.plot(p[:, 0], p[:, 1], "--", color=ULTRA, lw=2.8, label="A* planned" if k == 0 else None, zorder=3)
        track = poses(d, truth, t0, t1)
        ax.plot(track[:, 1], track[:, 2], color=GOLD, lw=3, label="driven", zorder=4)
        ax.plot(*track[0, 1:3], "o", color=GOLD, ms=11, mec=INK, zorder=5)
        ct = cross_track(navigating(d, track), paths)
        ax.set_title(title, loc="left", color=INK)
        ax.set_aspect("equal"); ax.grid(False); ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)")
        ax.legend(fontsize=13, loc="lower right", frameon=True)
        print(title, "cross-track", round(100 * ct.mean(), 1))
    axes[0].set_xlim(-1.9, 1.9); axes[0].set_ylim(-1.5, 1.8)
    axes[1].set_xlim(0.4, 3.1); axes[1].set_ylim(-1.9, 1.3)
    fig.savefig(OUT / "path_sim_vs_real.png", bbox_inches="tight")
    plt.close(fig)
    print("wrote path_sim_vs_real.png")


def tracking_figure():
    """Distance from the A* path: simulation (controller tests and the mission, EKF pose) vs the last 5 real runs."""
    import csv
    sim = pf.read(SIM_BAG, ["/robot_pose", "/planned_path", "/mission_status"])
    s0, s1 = sim_window(sim)
    groups = []
    for f, name in (("sim_u_lane_holonomic", "simulation\nU-lane"), ("sim_figure_eight_holonomic", "simulation\nfigure eight")):
        rows = list(csv.DictReader(open(svr.TRACK / f"{f}.csv")))
        groups.append((name, np.abs([float(r["error"]) for r in rows if r["true_error"]])))   # estimated pose, as on the robot
    groups.append(("simulation\nmission", cross_track(navigating(sim, poses(sim, "/robot_pose", s0, s1)),
                                                      last_path_per_leg(to_path(sim, s0, s1)))))
    per = real_cross_track()
    groups.append(("real robot\nlast 5 runs", np.concatenate(list(per.values()))))
    fig, ax = plt.subplots(figsize=(8.6, 6.8))
    bp = ax.boxplot([100 * g for _, g in groups], widths=0.5, showfliers=False, patch_artist=True,
                    medianprops=dict(color=INK, lw=2))
    for patch, col in zip(bp["boxes"], [LIGHT, LIGHT, LIGHT, TEAL]):
        patch.set_facecolor(col)
    ax.set_xticks(range(1, len(groups) + 1), [f"{n}\nmean {100 * g.mean():.1f} cm" for n, g in groups], fontsize=17)
    ax.tick_params(axis="y", labelsize=17)
    ax.set_ylabel("distance from the A* path (cm)", fontsize=18)
    ax.set_title("Off the A* path while driving (EKF pose)", loc="left", color=INK, fontsize=20)
    pf.save(fig, "tracking_sim_vs_real.png")
    print({n.replace("\n", " "): round(100 * g.mean(), 1) for n, g in groups}, {k: round(100 * v.mean(), 1) for k, v in per.items()})


def tracking_legs_figure():
    """Every A* leg of the last 5 real runs: distance from the path vs how far along it, while navigating; and the
    follower's commands on run 3. Gaps (the robot stopped to align or pick) are left as gaps."""
    cols = [VIOLET, ULTRA, TEAL, GOLD, RED]
    fig, (top, bot) = plt.subplots(2, 1, figsize=(13, 9), gridspec_kw={"height_ratios": [1.15, 1], "hspace": 0.42})
    allct = []
    for (k, name, run, a, b, *_), col in zip(LAST5, cols):
        d = bag(run)
        t0, t1 = clock(a), clock(b)
        track = navigating(d, poses(d, "/robot_pose", t0, t1))
        paths = to_path(d, t0, t1)
        first = True
        for j, (tp, p) in enumerate(paths):
            tn = paths[j + 1][0] if j + 1 < len(paths) else t1
            seg = track[(track[:, 0] >= tp) & (track[:, 0] < tn)]
            if len(seg) < 5:
                continue
            a0, b0 = p[:-1], p[1:]
            ab = b0 - a0
            lens = np.linalg.norm(ab, axis=1)
            cum = np.concatenate([[0], np.cumsum(lens)])
            ss, cc = [], []
            for t, x, y in seg:
                u = np.clip(((np.array([x, y]) - a0) * ab).sum(1) / np.maximum((ab * ab).sum(1), 1e-9), 0, 1)
                dist = np.linalg.norm(a0 + u[:, None] * ab - [x, y], axis=1)
                i = int(np.argmin(dist))
                ss.append(cum[i] + u[i] * lens[i]); cc.append(100 * dist[i])
            ss, cc = np.array(ss), np.array(cc)
            keep = (cc < 50) & (ss < cum[-1] - 0.15)            # the last 15 cm: hand-over to the final approach (status is 1 Hz)
            top.plot(ss[keep], cc[keep], color=col, lw=1.8, alpha=0.9, label=f"run {k}: {name}" if first else None)
            allct.extend(cc[keep]); first = False
    m = float(np.mean(allct))
    top.axhline(m, color=INK, lw=1.5, ls="--")
    top.text(1.0, m + 0.25, f"mean {m:.1f} cm ", color=INK, fontsize=14, ha="right", transform=top.get_yaxis_transform())
    top.set_xlabel("distance along the A* leg (m)"); top.set_ylabel("off the path (cm)")
    top.set_title("Every A* leg of the last 5 real runs: distance from the planned path (EKF pose)", loc="left", color=INK)
    top.legend(fontsize=11.5, ncol=3, loc="upper center", frameon=True, columnspacing=1.0)
    top.set_ylim(0, 9.5)
    # commands on run 3, with gaps where the follower was not driving
    k, name, run, a, b, *_ = LAST5[2]
    d = bag(run)
    t0, t1 = clock(a), clock(b)
    cmd = np.array([(t, *m.data[:3]) for t, m in d.get("/base_commands", []) if t0 <= t <= t1])
    nav = navigating(d, np.column_stack([cmd[:, 0], cmd[:, 1:3]]))
    keep = np.isin(cmd[:, 0], nav[:, 0])
    c = cmd[keep].astype(float)
    dt = np.diff(c[:, 0], prepend=c[0, 0])
    starts = np.where(dt > 0.5)[0]                       # a new leg after a stop
    dt[dt > 0.5] = 0.0
    drive_t = np.cumsum(dt)
    for k2, i0 in enumerate(np.concatenate([[0], starts])):
        bot.axvline(drive_t[i0], color=MUTED, lw=1.2, ls=":")
        bot.text(drive_t[i0] + 0.2, 31, f"leg {k2 + 1}", color=MUTED, fontsize=13)
    brk = np.insert(np.arange(len(c)).astype(float), starts, np.nan)
    sp = np.insert(100 * np.hypot(c[:, 1], c[:, 2]), starts, np.nan)
    tr = np.insert(c[:, 3], starts, np.nan)
    tt = np.insert(drive_t, starts, np.nan)
    bot.plot(tt, sp, color=VIOLET, lw=2, label="speed (cm/s)")
    bot.plot(tt, tr, color=GOLD, lw=1.8, label="turn (deg/s)")
    bot.axhline(0, color=MUTED, lw=1)
    bot.set_xlabel("driving time (s; stops to align and pick left out)"); bot.set_ylabel("command"); bot.set_ylim(-33, 36)
    bot.set_title(f"Waypoint follower commands while driving, run {k} ({name})", loc="left", color=INK)
    bot.legend(fontsize=12, loc="upper right", frameon=True)
    fig.savefig(OUT / "tracking_legs.png", bbox_inches="tight")
    plt.close(fig)
    print("wrote tracking_legs.png, mean", round(m, 1))


def act_last5_figure():
    """ACT tries per real run (last 5): misses and the pick."""
    fig, ax = plt.subplots(figsize=(8, 6.4))
    x = np.arange(len(LAST5))
    tries = np.array([r[5] for r in LAST5]); picks = np.array([r[6] for r in LAST5])
    ax.bar(x, tries - picks, 0.55, color=LIGHT, label="missed try")
    ax.bar(x, picks, 0.55, bottom=tries - picks, color=VIOLET, label="picked")
    for i, r in enumerate(LAST5):
        ax.text(i, tries[i] + 0.2, f"{picks[i]}/{tries[i]}", ha="center", color=INK, fontsize=15)
    ax.set_xticks(x, [f"run {r[0]}\ndoor {r[7]}" for r in LAST5])
    ax.set_ylabel("ACT tries until the cube was held")
    ax.set_ylim(0, tries.max() + 1.6)
    closed = [r for r in LAST5 if r[7] == "closed"]
    ax.set_title(f"Real robot, last 5 runs: {picks.sum()} picks in {tries.sum()} tries\n"
                 f"door closed (as in training): {sum(r[6] for r in closed)} in {sum(r[5] for r in closed)}",
                 loc="left", color=INK)
    ax.legend(fontsize=13, loc="upper left")
    pf.save(fig, "act_last5.png")


def map_figure(run, start, end, title, filename):
    """Room map, the A* legs and the driven track of one real mission (bag time start..end, local HH:MM:SS)."""
    import time
    import yaml
    day = time.strftime("%Y-%m-%d ", time.localtime(float(yaml.safe_load(open(run / "bag/metadata.yaml"))[
        "rosbag2_bagfile_information"]["starting_time"]["nanoseconds_since_epoch"]) / 1e9))
    t0, t1 = (time.mktime(time.strptime(day + t, "%Y-%m-%d %H:%M:%S")) for t in (start, end))
    d = pf.read(run / "bag", ["/room_map", "/planned_path", "/robot_pose", "/objects"])
    d = {k: [(t, m) for t, m in v if t0 <= t <= t1] for k, v in d.items()}
    grid_msg = d["/room_map"][-1][1]
    i = grid_msg.info
    g = np.array(grid_msg.data, np.int8).reshape(i.height, i.width)
    ext = (i.origin.position.x, i.origin.position.x + i.width * i.resolution,
           i.origin.position.y, i.origin.position.y + i.height * i.resolution)
    img = np.ones(g.shape + (3,))
    img[g < 0] = (0.93, 0.91, 0.95)
    img[g >= 50] = (0.36, 0.30, 0.42)
    pose = np.array([(m.pose.position.x, m.pose.position.y) for _, m in d["/robot_pose"]])
    paths = [np.array([(q.pose.position.x, q.pose.position.y) for q in m.poses])
             for _, m in d["/planned_path"] if len(m.poses) > 1]
    cubes = {o.name.split("_")[0]: (o.pose.position.x, o.pose.position.y) for o in d["/objects"][0][1].objects}
    root = Path(pf.__file__).resolve().parents[1]
    home = yaml.safe_load(open(root / "roomrunner/roomrunner_bringup/config/places.yaml"))["places"]["home"]
    fig, ax = plt.subplots(figsize=(6.3, 6.5))
    ax.imshow(img, origin="lower", extent=ext, interpolation="nearest")
    for k, p in enumerate(paths):
        ax.plot(p[:, 0], p[:, 1], "--", color=ULTRA, lw=2.4, label="A* path" if k == 0 else None, zorder=3)
    ax.plot(pose[:, 0], pose[:, 1], color=GOLD, lw=3, label="driven (EKF pose)", zorder=4)
    ax.plot(*pose[0], "o", color=GOLD, ms=11, mec=INK, zorder=5)
    ax.annotate("start", pose[0], xytext=(8, -16), textcoords="offset points", color=INK, fontsize=14)
    for k, (mid, (mx, my, *_)) in enumerate(pf.MARKERS.items()):
        ax.plot(mx, my, "s", color=VIOLET, ms=10, label="wall marker" if k == 0 else None, zorder=5)
        ax.annotate(f"M{mid}", (mx, my), xytext=(6, 4), textcoords="offset points", fontsize=13, color=VIOLET)
    colours = {"violet": ULTRA, "red": RED, "yellow": GOLD}
    for name, (cx, cy) in cubes.items():
        ax.plot(cx, cy, "s", color=colours.get(name, INK), ms=13, mec=INK, zorder=6)
        ax.annotate(name, (cx, cy), xytext=(9, -5), textcoords="offset points", fontsize=13, color=INK)
    ax.plot(home["x"], home["y"], "*", color=VIOLET, ms=20, mec="white", label="home", zorder=6)
    ax.set_xlim(-0.3, 3.3)
    ax.set_ylim(-2.1, 1.75)
    ax.set_aspect("equal")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.grid(False)
    ax.legend(loc="lower right", fontsize=13, frameon=True)
    ax.set_title(title, loc="left", color=INK)
    pf.save(fig, filename)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--only", choices=["il", "rest", "map", "simreal", "legs"], default=None)
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.only in (None, "rest"):
        pf.main()
        svr.main()
    if args.only in (None, "il"):
        imitation_figures()
        offline_figure()
    if args.only in (None, "simreal"):
        localization_figure()
        path_figure()
        tracking_figure()
        tracking_legs_figure()
        act_last5_figure()
    if args.only == "legs":
        tracking_legs_figure()
    if args.only in (None, "map"):
        map_figure(pf.RUNS / "run_20261210_door", "22:21:41", "22:23:25",
                   "Violet mission: A* legs and track", "map_violet_mission.png")


if __name__ == "__main__":
    main()
