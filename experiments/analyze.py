"""Plots and numbers for the report and website, from CSV logs in experiments/data/ (not in git).

    python3 experiments/analyze.py e1      e1_checkpoints.csv and e1_timeseries.csv from run_e1.py:
                                           route, run, checkpoint/t, true_x/y/yaw, <estimator>_x/y/yaw
    python3 experiments/analyze.py e2      e2_trials.csv (from run_e2.py): id,steps,planner,valid,replans,success,...
    python3 experiments/analyze.py localization <name>   ~/roomrunner_data/sim_runs/<name>.csv (record_sim.py):
                                           true vs estimated path, and the localization error over time
    python3 experiments/analyze.py tracking [dir]   ~/roomrunner_data/tracking/<trajectory>_<controller>.csv
                                           (trajectory_follower logs; sim.launch.py trajectory:=...)
    python3 experiments/analyze.py pickup  pickup_trials.csv (from il/evaluate.py): method,object,position,trial,success,...
    python3 experiments/analyze.py astar   sim_overhead_grid.json (an /occupancy_grid snapshot): the same routes planned by
                                           plain A* and with the clearance cost (path_planner clearance_weight)
    python3 experiments/analyze.py obstacles   the obstacles found in that grid vs the simulator's true boxes
    python3 experiments/analyze.py missions    sim_missions.csv vs sim_missions_clearance.csv (run_sim_missions.py)

PNG files are written to experiments/plots/.
"""
import csv
import math
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from metrics import rmse, success_rate, task_summary

HERE = Path(__file__).resolve().parent
DATA, PLOTS = HERE / "data", HERE / "plots"
BLUE, ORANGE, GREY = "#2a78d6", "#eb6834", "#8a8984"


def rows(name):
    with open(DATA / name) as f:
        return list(csv.DictReader(f))


def save(fig, name):
    PLOTS.mkdir(exist_ok=True)
    fig.tight_layout()
    fig.savefig(PLOTS / name, dpi=200)
    print("wrote", PLOTS / name)


def e1():
    """E1 (run_e1.py): position RMSE of every estimator at the checkpoints, per route, and the error over time."""
    sys.path.insert(0, str(HERE))
    from e1 import summarize
    r = rows("e1_checkpoints.csv")
    estimators = [k[:-2] for k in r[0] if k.endswith("_x") and k != "true_x"]
    table = summarize(r, estimators)
    routes = sorted({route for route, _ in table if route != "all"})
    print("E1 position error at the checkpoints (RMSE / max, cm; n visits):")
    for route in routes + ["all"]:
        print(f"  {route:10s} " + "   ".join(f"{e} {100 * table[(route, e)][0]:5.1f} / {100 * table[(route, e)][1]:5.1f}"
                                          f" (n {table[(route, e)][2]})" for e in estimators if (route, e) in table))
    colors = {"odom": GREY, "pf": BLUE, "ekf": ORANGE}
    width = 0.8 / len(estimators)
    fig, ax = plt.subplots(figsize=(5, 3))
    for i, e in enumerate(estimators):
        ax.bar([k + (i - (len(estimators) - 1) / 2) * width for k in range(len(routes) + 1)],
               [100 * table[(route, e)][0] if (route, e) in table else 0 for route in routes + ["all"]], width,
               label={"odom": "odometry", "pf": "particle filter"}.get(e, e), color=colors.get(e, GREY))
    ax.set_xticks(range(len(routes) + 1))
    ax.set_xticklabels(routes + ["all"])
    ax.set_ylabel("position RMSE (cm)")
    ax.legend(frameon=False, fontsize=8)
    save(fig, "e1_rmse.png")
    if (DATA / "e1_timeseries.csv").exists():
        t = rows("e1_timeseries.csv")
        fig, ax = plt.subplots(figsize=(7, 3))
        for e in estimators:
            for key in sorted({(x["route"], x["run"]) for x in t}):
                run = [x for x in t if (x["route"], x["run"]) == key and x[f"{e}_x"]]
                ax.plot([float(x["t"]) for x in run],
                        [100 * math.hypot(float(x[f"{e}_x"]) - float(x["true_x"]), float(x[f"{e}_y"]) - float(x["true_y"]))
                         for x in run], color=colors.get(e, GREY), lw=0.8, alpha=0.7,
                        label={"odom": "odometry", "pf": "particle filter"}.get(e, e) if key == min({(x["route"], x["run"]) for x in t}) else None)
        ax.set_xlabel("time in the run (s)")
        ax.set_ylabel("position error (cm)")
        ax.legend(frameon=False, fontsize=8)
        save(fig, "e1_error_over_time.png")


def e2():
    raw = rows("e2_trials.csv")
    trials = [dict(planner=x["planner"], valid=x["valid"] == "1", replans=int(x["replans"]), success=x["success"] == "1")
              for x in raw]
    summary = task_summary(trials)
    for planner, s in summary.items():
        print(f"E2 {planner}: SR {s['SR']:.2f}, valid plans {s['valid_fraction']:.2f}, "
              f"re-plans {s['mean_replans']:.2f} over {s['trials']} trials")
    names = list(summary)
    colors = [BLUE, ORANGE, GREY]
    fig, ax = plt.subplots(figsize=(4, 3))
    ax.bar(names, [summary[n]["SR"] for n in names], color=[colors[i % 3] for i in range(len(names))])
    ax.set_ylim(0, 1)
    ax.set_ylabel("task success rate")
    save(fig, "e2_success_rate.png")

    # Success rate by number of steps (1 to 4), one bar per planner
    steps = sorted({int(x["steps"]) for x in raw})
    width = 0.8 / len(names)
    fig, ax = plt.subplots(figsize=(5, 3))
    for i, name in enumerate(names):
        rates = [success_rate([x["success"] == "1" for x in raw if x["planner"] == name and int(x["steps"]) == n])
                 for n in steps]
        ax.bar([n + (i - (len(names) - 1) / 2) * width for n in steps], rates, width, label=name, color=colors[i % 3])
    ax.set_xticks(steps)
    ax.set_xlabel("steps in the request")
    ax.set_ylim(0, 1)
    ax.set_ylabel("task success rate")
    ax.legend()
    save(fig, "e2_success_by_steps.png")


def pickup():
    r = rows("pickup_trials.csv")
    methods = sorted({x["method"] for x in r}, key=lambda m: (m != "scripted", m))     # scripted first
    objects = sorted({x["object"] for x in r})
    colors = [GREY, BLUE, ORANGE]
    sr = {m: success_rate([x["success"] == "1" for x in r if x["method"] == m]) for m in methods}
    for m in methods:
        n = sum(x["method"] == m for x in r)
        per = ", ".join(f"{o} {success_rate([x['success'] == '1' for x in r if x['method'] == m and x['object'] == o]):.2f}"
                        for o in objects if any(x["method"] == m and x["object"] == o for x in r))
        print(f"pickup {m}: SR {sr[m]:.2f} over {n} trials ({per})")
    fig, ax = plt.subplots(figsize=(4, 3))
    ax.bar(methods, [sr[m] for m in methods], color=colors[:len(methods)])
    ax.set_ylim(0, 1)
    ax.set_ylabel("pickup success rate (held-out positions)")
    save(fig, "pickup_success_rate.png")

    # By object, one bar per method
    width = 0.8 / len(methods)
    fig, ax = plt.subplots(figsize=(5, 3))
    for i, m in enumerate(methods):
        rates = [success_rate([x["success"] == "1" for x in r if x["method"] == m and x["object"] == o] or [0])
                 for o in objects]
        ax.bar([k + (i - (len(methods) - 1) / 2) * width for k in range(len(objects))], rates, width, label=m,
               color=colors[i % 3])
    ax.set_xticks(range(len(objects)))
    ax.set_xticklabels([o.replace("_", " ") for o in objects])
    ax.set_ylim(0, 1)
    ax.set_ylabel("pickup success rate")
    ax.legend()
    save(fig, "pickup_by_object.png")


def localization():
    """A recorded simulator run: the robot's true path against its wall-marker estimate, and the error over time
    with the mission's phases."""
    name = sys.argv[2] if len(sys.argv) > 2 else sys.exit("usage: analyze.py localization <name>")
    path = Path(name).expanduser()
    if not path.suffix:
        path = Path.home() / "roomrunner_data" / "sim_runs" / f"{name}.csv"
    r = list(csv.DictReader(open(path)))
    t = [float(x["t"]) for x in r]
    error = [100 * math.hypot(float(x["true_x"]) - float(x["est_x"]), float(x["true_y"]) - float(x["est_y"])) for x in r]
    heading = [abs(math.degrees(math.atan2(math.sin(float(x["true_yaw"]) - float(x["est_yaw"])),
                                           math.cos(float(x["true_yaw"]) - float(x["est_yaw"]))))) for x in r]
    rms = math.sqrt(sum(e * e for e in error) / len(error))
    print(f"localization {path.stem}: position RMS {rms:.1f} cm, max {max(error):.1f} cm; heading RMS "
          f"{math.sqrt(sum(h * h for h in heading) / len(heading)):.1f} deg over {t[-1]:.0f} s")
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(11, 4), gridspec_kw={"width_ratios": [1, 1.4]})
    ax.plot([float(x["true_x"]) for x in r], [float(x["true_y"]) for x in r], color="tab:green", lw=2, label="true")
    ax.plot([float(x["est_x"]) for x in r], [float(x["est_y"]) for x in r], color=BLUE, lw=1, label="wall-marker estimate")
    ax.set_aspect("equal")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.legend(fontsize=8)
    bx.plot(t, error, color=BLUE, lw=1)
    bx.set_xlabel("time (s)")
    bx.set_ylabel("position error (cm)")
    states = [x["state"] for x in r]
    for i, state in enumerate(states):                      # label where each mission phase starts
        if state and (i == 0 or state != states[i - 1]) and state not in ("IDLE", "ALIGN"):
            bx.axvline(t[i], color=GREY, lw=0.6, ls="--")
            bx.text(t[i], max(error) * 0.97, state.replace("PLAN_TO_", "PLAN ").lower(), rotation=90, fontsize=7,
                    va="top", color="0.35")
    save(fig, f"localization_{path.stem}.png")


def tracking():
    """Path tracking: for each trajectory, the reference and the path each controller really drove (simulator
    ground truth when logged, else the robot's own estimate), and the cross-track error over time."""
    sys.path.insert(0, str(HERE.parent / "roomrunner" / "roomrunner_control"))
    from roomrunner_control.trajectory import load_trajectory
    folder = Path(sys.argv[2]).expanduser() if len(sys.argv) > 2 else Path.home() / "roomrunner_data" / "tracking"
    config = HERE.parent / "roomrunner" / "roomrunner_bringup" / "config" / "trajectories.yaml"
    runs = {}
    for f in sorted(folder.glob("*.csv")):
        for controller in ("pure_pursuit", "stanley", "holonomic"):
            if f.stem.endswith("_" + controller):
                runs.setdefault(f.stem[:-len(controller) - 1], {})[controller] = list(csv.DictReader(open(f)))
    if not runs:
        sys.exit(f"no tracking logs in {folder}")
    colors = {"pure_pursuit": BLUE, "stanley": ORANGE, "holonomic": GREY}
    for name, by_controller in runs.items():
        path = load_trajectory(config, name)
        fig, (ax, bx) = plt.subplots(1, 2, figsize=(10, 4))
        ax.plot(path.xy[:, 0], path.xy[:, 1], color="black", lw=3, alpha=0.25, label="reference")
        for controller, r in by_controller.items():
            r = [x for x in r if x["aligned"] == "1"]
            truth = bool(r and r[0]["true_x"])
            xs = [float(x["true_x" if truth else "x"]) for x in r]
            ys = [float(x["true_y" if truth else "y"]) for x in r]
            e = [float(x["true_error" if truth else "error"]) for x in r]
            rms = math.sqrt(sum(v * v for v in e) / len(e))
            seen = [float(x["error"]) for x in r]                   # what the controller saw (its pose estimate)
            line = f"tracking {name} {controller}: RMS {100 * rms:.1f} cm, max {100 * max(map(abs, e)):.1f} cm"
            if truth:
                line += (f" (true pose; by the robot's own estimate RMS "
                         f"{100 * math.sqrt(sum(v * v for v in seen) / len(seen)):.1f} cm)")
            print(line + f", {float(r[-1]['t']):.0f} s")
            ax.plot(xs, ys, color=colors[controller], lw=1.2, label=controller)
            bx.plot([float(x["t"]) for x in r], [100 * v for v in e], color=colors[controller], lw=1, label=controller)
        ax.set_aspect("equal")
        ax.set_xlabel("x (m)")
        ax.set_ylabel("y (m)")
        ax.legend(fontsize=7)
        bx.axhline(0, color="black", lw=0.5)
        bx.set_xlabel("time (s)")
        bx.set_ylabel("cross-track error (cm)")
        save(fig, f"tracking_{name}.png")


def sim_grid():
    """The /occupancy_grid snapshot of the simulator: (occupied bool array, origin, resolution)."""
    import json
    import numpy as np
    g = json.loads((DATA / "sim_overhead_grid.json").read_text())
    grid = np.array(g["data"], dtype=np.int16).reshape(g["height"], g["width"])
    return grid != 0, tuple(g["origin"]), g["resolution"]


def sim_room():
    import yaml
    return yaml.safe_load((HERE.parent / "roomrunner" / "roomrunner_sim" / "config" / "sim_room.yaml").read_text())


def astar():
    """The same routes on the simulator's obstacle grid, planned by plain A* (shortest) and with the clearance
    cost (path_planner defaults: robot_radius 0.30, clearance_weight 2.0, comfort_distance 0.25)."""
    import numpy as np
    sys.path.insert(0, str(HERE.parent / "roomrunner" / "roomrunner_planning"))
    from roomrunner_planning.astar import (astar as plan, cell_to_world, clearance_cost, inflate, nearest_free,
                                          path_length, world_to_cell)
    occupied, origin, res = sim_grid()
    radius, comfort, weight = 0.30 / res, 0.25 / res, 2.0
    blocked = inflate(occupied, radius)
    extra = clearance_cost(occupied, radius, comfort, weight)
    room = sim_room()
    tray = room["tray"]["position"]
    routes = {"home -> tray": ((-1.4, -1.0), (tray[0] - 0.24, tray[1])),
              "violet cube -> tray": ((-1.0 + 0.24, 1.1), (tray[0] - 0.24, tray[1])),
              "red cube -> home": ((1.6 - 0.24, -0.2), (-1.4, -1.0))}
    fig, axes = plt.subplots(1, len(routes), figsize=(5 * len(routes), 4.2))
    extent = (origin[0], origin[0] + occupied.shape[1] * res, origin[1], origin[1] + occupied.shape[0] * res)
    ys, xs = np.nonzero(occupied)
    for ax, (name, (start, goal)) in zip(axes, routes.items()):
        ax.imshow(np.where(blocked, 0.75, 0) + np.where(occupied, 0.25, 0) + extra / weight * 0.15, origin="lower",
                  extent=extent, cmap="Greys", vmin=0, vmax=1.2)
        line = []
        for label, cost, colour in (("plain A*", None, ORANGE), ("with clearance cost", extra, BLUE)):
            s0 = nearest_free(blocked, world_to_cell(*start, origin, res))
            g0 = nearest_free(blocked, world_to_cell(*goal, origin, res))
            cells = plan(blocked, s0, g0, cost)
            pts = np.array([cell_to_world(r, c, origin, res) for r, c in cells])
            obstacle_xy = np.column_stack([origin[0] + (xs + 0.5) * res, origin[1] + (ys + 0.5) * res])
            clear = np.array([np.hypot(*(obstacle_xy - p).T).min() for p in pts])
            gap = clear.mean()                       # average distance to the nearest obstacle along the path
            ax.plot(pts[:, 0], pts[:, 1], color=colour, lw=2,
                    label=f"{label}: {path_length(cells, res):.2f} m, mean clearance {100 * gap:.0f} cm")
            line.append(f"{label} {path_length(cells, res):.2f} m (mean distance to obstacles {100 * gap:.0f} cm)")
        ax.plot(*start, "o", color="black"); ax.plot(*goal, "*", color="black", ms=10)
        ax.set_title(name); ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)"); ax.legend(fontsize=7, loc="lower right")
        print(f"astar {name}: " + "; ".join(line))
    save(fig, "astar_clearance.png")


def obstacles():
    """Obstacles found in the overhead grid (overhead_pipeline.obstacle_boxes) vs the simulator's true boxes."""
    import matplotlib.patches as patches
    import numpy as np
    sys.path.insert(0, str(HERE.parent / "roomrunner" / "roomrunner_perception"))
    from roomrunner_perception.overhead_pipeline import obstacle_boxes
    occupied, origin, res = sim_grid()
    room = sim_room()
    objects = [tuple(v[:2]) for v in room["cuboids"].values()] + [tuple(room["tray"]["position"])]
    found = obstacle_boxes(np.where(occupied, 100, 0), origin, res, objects=objects)
    true = [{"x": (b[0] + b[2]) / 2, "y": (b[1] + b[3]) / 2, "size_x": b[2] - b[0], "size_y": b[3] - b[1]}
            for b in room["obstacles"]]
    fig, ax = plt.subplots(figsize=(7, 5.5))
    extent = (origin[0], origin[0] + occupied.shape[1] * res, origin[1], origin[1] + occupied.shape[0] * res)
    ax.imshow(occupied, origin="lower", extent=extent, cmap="Greys", alpha=0.35)
    for boxes, colour, label in ((true, "black", "true obstacle"), (found, ORANGE, "found by the overhead camera")):
        for i, b in enumerate(boxes):
            ax.add_patch(patches.Rectangle((b["x"] - b["size_x"] / 2, b["y"] - b["size_y"] / 2), b["size_x"],
                                           b["size_y"], fill=False, ec=colour, lw=2, ls="-" if colour == "black" else "--",
                                           label=label if i == 0 else None))
            ax.plot(b["x"], b["y"], "+", color=colour, ms=10)
    for t in true:
        f = min(found, key=lambda b: math.hypot(b["x"] - t["x"], b["y"] - t["y"]))
        print(f"obstacle true ({t['x']:.2f}, {t['y']:.2f}) {t['size_x']:.2f} x {t['size_y']:.2f} m -> found "
              f"({f['x']:.2f}, {f['y']:.2f}) {f['size_x']:.2f} x {f['size_y']:.2f} m: centre "
              f"{100 * math.hypot(f['x'] - t['x'], f['y'] - t['y']):.1f} cm off")
    ax.set_xlim(extent[:2]); ax.set_ylim(extent[2:]); ax.set_aspect("equal")
    ax.set_xlabel("x (m), wall-marker frame"); ax.set_ylabel("y (m)"); ax.legend(fontsize=8, loc="upper left")
    ax.set_title("Obstacles: overhead camera vs truth (simulator)")
    save(fig, "obstacles_vs_truth.png")


def missions():
    """The simulator missions before and after the clearance cost (run_sim_missions.py logs)."""
    import numpy as np
    before, after = rows("sim_missions.csv"), rows("sim_missions_clearance.csv")
    names = [r["request"].replace("bring the ", "").replace(" cuboid", "").replace(" then go home", " + home")
             for r in before]
    x = np.arange(len(names))
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.5))
    for k, (data, label, colour) in enumerate(((before, "shortest-path A*", GREY), (after, "with clearance cost", BLUE))):
        a1.bar(x + (k - 0.5) * 0.38, [float(r["seconds"]) for r in data], 0.38, color=colour, label=label)
        a2.bar(x + (k - 0.5) * 0.38, [float(r["worst_localization_error_cm"]) for r in data], 0.38, color=colour,
               label=label)
    for ax, title in ((a1, "mission time (s)"), (a2, "worst localization error (cm)")):
        ax.set_xticks(x); ax.set_xticklabels(names, rotation=30, ha="right", fontsize=8); ax.set_title(title)
        ax.legend(fontsize=8)
    done = [sum(r["result"] == "DONE" for r in d) for d in (before, after)]
    fig.suptitle(f"Simulator missions: {done[0]}/{len(before)} and {done[1]}/{len(after)} DONE")
    save(fig, "sim_missions.png")


if __name__ == "__main__":
    commands = {"e1": e1, "e2": e2, "pickup": pickup, "tracking": tracking, "localization": localization,
                "astar": astar, "obstacles": obstacles, "missions": missions}
    if len(sys.argv) < 2 or sys.argv[1] not in commands:
        sys.exit(__doc__)
    commands[sys.argv[1]]()
