"""E1 helpers: routes, odometry re-zeroed at the start, error summary (no ROS)."""
import math
import sys
from pathlib import Path

import pytest
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
from e1 import columns, load_routes, odom_anchor, odom_in_map, summarize  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
ROOM = yaml.safe_load((ROOT / "roomrunner" / "roomrunner_sim" / "config" / "sim_room.yaml").read_text())


def test_odometry_starts_each_run_at_the_true_start():
    T = odom_anchor((-1.4, -1.0, -math.pi / 2), (3.0, 2.0, 0.5))      # odometry has drifted elsewhere
    assert odom_in_map(T, (3.0, 2.0, 0.5)) == pytest.approx((-1.4, -1.0, -math.pi / 2))
    # 1 m forward in odometry's own frame is 1 m along the robot's true heading (here -y)
    forward = (3.0 + math.cos(0.5), 2.0 + math.sin(0.5), 0.5)
    assert odom_in_map(T, forward) == pytest.approx((-1.4, -2.0, -math.pi / 2))


def test_summary_per_route_and_overall():
    rows = [{"route": "a", "true_x": "0", "true_y": "0", "pf_x": "0.03", "pf_y": "0.04", "odom_x": "0.3", "odom_y": "0"},
            {"route": "b", "true_x": "1", "true_y": "1", "pf_x": "1", "pf_y": "1", "odom_x": "1", "odom_y": "1.1"},
            {"route": "b", "true_x": "1", "true_y": "1", "pf_x": "", "pf_y": "", "odom_x": "1", "odom_y": "1"}]
    table = summarize(rows, ["odom", "pf"])
    assert table[("a", "pf")] == pytest.approx((0.05, 0.05, 1))
    assert table[("b", "pf")][2] == 1                                   # the missing estimate is skipped
    assert table[("all", "odom")][1] == pytest.approx(0.3)
    assert columns(["t"], ["odom"]) == ["t", "odom_x", "odom_y", "odom_yaw"]


def test_sim_routes_stay_clear_of_the_room():
    g, margin = ROOM["grid"], 0.30
    things = [(x, y) for x, y, _ in ROOM["cuboids"].values()] + [tuple(ROOM["tray"]["position"])]
    for name, points in load_routes().items():
        if not name.startswith("sim_"):
            continue
        for x, y, _ in points:
            assert g["origin"][0] + margin <= x <= g["origin"][0] + g["width"] - margin, (name, x, y)
            assert g["origin"][1] + margin <= y <= g["origin"][1] + g["height"] - margin, (name, x, y)
            for x0, y0, x1, y1, _ in ROOM["obstacles"]:
                gap = math.hypot(max(x0 - x, 0, x - x1), max(y0 - y, 0, y - y1))
                assert gap >= margin, (name, x, y)
            assert all(math.dist((x, y), t) >= margin for t in things), (name, x, y)
