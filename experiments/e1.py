"""E1 helpers (plain Python, no ROS): routes, re-zeroed odometry in the map frame, error summaries.

    routes = load_routes()                               # e1_routes.yaml
    T = odom_anchor(true_start, odom_start)             # where odometry alone would put the robot, from the start
    x, y, yaw = odom_in_map(T, odom_pose)
    table = summarize(rows, estimators)                  # RMSE and max per route and estimator

Odometry runs in its own "odom" frame from wherever it started. For a fair comparison on every run, it is
anchored at the run's start: T_map_odom = T_map_base(true start) * T_odom_base(start)^-1, so odometry alone
begins each run exactly right and drifts from there. Units: metres and radians.
"""
import math
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "roomrunner" / "roomrunner_localization"))
from roomrunner_localization.transform2d import compose, invert, matrix, transform_pose  # noqa: E402

ROUTES = Path(__file__).resolve().parent / "e1_routes.yaml"
CHECKPOINT_COLUMNS = ["route", "run", "checkpoint", "true_x", "true_y", "true_yaw"]
TIMESERIES_COLUMNS = ["route", "run", "t", "true_x", "true_y", "true_yaw"]


def load_routes(path=ROUTES):
    """{route: [(x, y, yaw rad), ...]}"""
    data = yaml.safe_load(Path(path).read_text())["routes"]
    return {name: [(x, y, math.radians(yaw)) for x, y, yaw in points] for name, points in data.items()}


def odom_anchor(true_start, odom_start):
    return compose(matrix(*true_start), invert(matrix(*odom_start)))


def odom_in_map(T_map_odom, odom_pose):
    return transform_pose(T_map_odom, odom_pose)


def columns(base, estimators):
    return base + [f"{e}_{c}" for e in estimators for c in ("x", "y", "yaw")]


def summarize(rows, estimators):
    """{(route, estimator): (RMSE m, max error m, n)} over checkpoint rows (dicts with true_x/y and <e>_x/y)."""
    out = {}
    for route in sorted({r["route"] for r in rows}) + ["all"]:
        mine = [r for r in rows if route == "all" or r["route"] == route]
        for e in estimators:
            errors = [math.hypot(float(r[f"{e}_x"]) - float(r["true_x"]), float(r[f"{e}_y"]) - float(r["true_y"]))
                      for r in mine if r.get(f"{e}_x") not in (None, "")]
            if errors:
                out[(route, e)] = (math.sqrt(sum(v * v for v in errors) / len(errors)), max(errors), len(errors))
    return out
