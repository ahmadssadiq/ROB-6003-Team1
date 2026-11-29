"""Trajectories and the path-tracking controllers, open loop and closed loop on the simulated base."""
import math
from pathlib import Path as File

import pytest

from roomrunner_control.sim_base import BASE, simulate_tracking
from roomrunner_control.tracking import CONTROLLERS, Tracker, command, speed, DEFAULTS
from roomrunner_control.trajectory import Path, figure_eight, load_trajectory

CONFIG = File(__file__).resolve().parents[2] / "roomrunner_bringup" / "config" / "trajectories.yaml"
STRAIGHT = Path([(0.0, 0.0), (2.0, 0.0)])


def test_path_is_evenly_spaced_and_smooth():
    path = Path.from_waypoints([(0, 0), (1, 0), (1, 1)])
    steps = [math.dist(a, b) for a, b in zip(path.xy, path.xy[1:])]
    assert max(steps) <= 0.0201 and path.xy[0] == pytest.approx((0, 0)) and path.xy[-1] == pytest.approx((1, 1))
    assert path.curvature(len(path.xy) // 2) > 0                      # a left turn


def test_projection_sign_and_heading():
    i, e = STRAIGHT.project((0.5, 0.1))
    assert STRAIGHT.xy[i] == pytest.approx((0.5, 0.0), abs=0.011) and e == pytest.approx(0.1)
    assert STRAIGHT.project((0.5, -0.1))[1] == pytest.approx(-0.1) and STRAIGHT.heading(i) == pytest.approx(0.0)


def test_figure_eight_crossing_does_not_jump_branches():
    path = Path(figure_eight((0, 0), 1.0, 0.5))
    middle = len(path.xy) // 2                                        # the second pass through the centre
    i, _ = path.project((0.0, 0.0), hint=middle - 5)
    assert abs(i - middle) < 15


def test_speed_slows_in_curves_and_stops_at_the_end():
    curve = Path.from_waypoints([(0, 0), (1, 0), (1.2, 0.2), (1.2, 1.2)])
    p = DEFAULTS
    straight_i = 5
    corner_i = int(min(range(len(curve.xy)), key=lambda k: math.dist(curve.xy[k], (1.15, 0.05))))
    assert speed(curve, straight_i, p) == pytest.approx(p["max_speed"])
    assert speed(curve, corner_i, p) < p["max_speed"]
    assert speed(curve, len(curve.xy) - 1, p) == pytest.approx(0.0, abs=1e-6)


@pytest.mark.parametrize("controller", CONTROLLERS)
def test_every_controller_steers_back_toward_the_path(controller):
    i, e = STRAIGHT.project((0.5, 0.2))                               # left of the path, heading along it
    forward, left, turn = command(controller, (0.5, 0.2, 0.0), STRAIGHT, i, e)
    assert forward > 0 and (turn < 0 or left < 0)                    # turns right or moves right


@pytest.mark.parametrize("controller", CONTROLLERS)
def test_sample_trajectories_tracked_within_3_cm(controller):
    for name, start in [("sim_u_lane", (-1.4, -1.0, -math.pi / 2)), ("sim_figure_eight", (0.8, -0.9, 0.0))]:
        r = simulate_tracking(load_trajectory(CONFIG, name), controller, start)
        assert r["reached"] and r["rms_error"] < 0.03 and r["final_error"] < 0.06, (name, r["rms_error"])


@pytest.mark.parametrize("controller", CONTROLLERS)
def test_recovers_from_a_start_15_cm_off_the_path(controller):
    r = simulate_tracking(load_trajectory(CONFIG, "sim_u_lane"), controller, (-1.25, -1.0, math.pi / 2),
                          base=dict(BASE, deadband=0.03))
    late = [abs(e) for t, *_, e in r["trajectory"] if t > 10.0]
    assert r["reached"] and max(late) < 0.04


def test_tracker_turns_on_the_spot_first():
    tracker = Tracker(STRAIGHT)
    (forward, left, turn), _, done = tracker.step((0.0, 0.0, math.pi / 2))      # facing 90 deg off
    assert forward == 0 and left == 0 and turn < 0 and not done and not tracker.aligned
    tracker.step((0.0, 0.0, 0.05))
    assert tracker.aligned


def test_unknown_trajectory_and_controller():
    with pytest.raises(ValueError):
        load_trajectory(CONFIG, "nope")
    with pytest.raises(ValueError):
        Tracker(STRAIGHT, "bang_bang")
