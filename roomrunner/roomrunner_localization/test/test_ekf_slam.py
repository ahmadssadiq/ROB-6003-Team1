"""EKF-SLAM (experimental): new landmarks, the Jacobian, gating, and a closed-loop drive that maps the room."""
import math

import numpy as np
import pytest

from roomrunner_localization.ekf import expected
from roomrunner_localization.ekf_slam import EKFSLAM, landmark_errors

NOISE = [0.1, 0.1, 0.002, 0.002]          # the particle filter's motion_noise (as test_ekf.py)
SIGMAS = [0.1, 0.087, 0.1]                # its measurement_sigmas
SLAM_SIGMAS = [0.03, 0.02, 0.03]          # slam_node default: closer to the detections' real noise (see ekf_slam.py)
# a 6 x 5 m room like the simulator's: markers on the four walls, all facing into the room
MARKERS = {10: (3.0, -1.2, math.pi), 11: (3.0, 0.9, math.pi), 12: (1.5, 2.5, -math.pi / 2),
           13: (-0.8, 2.5, -math.pi / 2), 14: (-3.0, 1.4, 0.0), 15: (-3.0, -0.9, 0.0),
           16: (-1.9, -2.5, math.pi / 2), 17: (0.4, -2.5, math.pi / 2)}
TIGHT = np.diag([1e-6, 1e-6, 1e-6])


def test_a_new_marker_is_placed_by_the_inverse_measurement():
    slam = EKFSLAM((0.5, -0.3, 0.4), TIGHT)
    assert slam.update(10, expected((0.5, -0.3, 0.4), MARKERS[10]), SIGMAS) == "new"
    mx, my, mf, cov = slam.landmarks()[10]
    assert (mx, my) == pytest.approx(MARKERS[10][:2]) and abs(math.remainder(mf - MARKERS[10][2], 2 * math.pi)) < 1e-9
    assert np.allclose(slam.P, slam.P.T) and np.all(np.linalg.eigvalsh(slam.P) > -1e-12)
    assert np.abs(slam.P[3:, :3]).sum() > 0                        # correlated with the robot


def test_analytic_jacobian_matches_finite_differences():
    """The update's H (robot and landmark columns), checked numerically, as one would in the report."""
    state = np.array([0.4, -0.2, 0.3, 2.5, 1.0, math.pi])

    def h(v):
        return np.array(expected(v[:3], v[3:6]))

    dx, dy = state[3] - state[0], state[4] - state[1]
    r, q = math.hypot(dx, dy), dx * dx + dy * dy
    analytic = np.array([[-dx / r, -dy / r, 0, dx / r, dy / r, 0],
                         [dy / q, -dx / q, -1, -dy / q, dx / q, 0],
                         [0, 0, -1, 0, 0, 1]])
    numeric = np.zeros((3, 6))
    for j in range(6):
        e = np.zeros(6)
        e[j] = 1e-6
        numeric[:, j] = (h(state + e) - h(state - e)) / 2e-6
    assert analytic == pytest.approx(numeric, abs=1e-5)


def test_prediction_moves_only_the_robot():
    slam = EKFSLAM((0.0, 0.0, 0.0), TIGHT)
    slam.update(10, expected((0.0, 0.0, 0.0), MARKERS[10]), SIGMAS)
    before = slam.landmarks()[10][:3]
    slam.predict((0.5, 0.0, 0.2), NOISE)
    assert slam.pose == pytest.approx((0.5, 0.0, 0.2)) and slam.landmarks()[10][:3] == pytest.approx(before)
    assert np.allclose(slam.P, slam.P.T)


def test_a_flipped_marker_is_rejected_by_the_gate():
    slam = EKFSLAM((0.0, 0.0, 0.0), TIGHT)
    slam.update(10, expected((0.0, 0.0, 0.0), MARKERS[10]), SIGMAS)
    r, b, f = expected((0.0, 0.0, 0.0), MARKERS[10])
    assert slam.update(10, (r, b, f + math.pi), SIGMAS) is False


def drive(seed=0, steps=600):
    """A loop around the room (radius 1.4 m) twice, with biased noisy odometry and noisy detections of the
    markers in view (range under 4 m, within 35 deg), as test_ekf.py's drive. Returns the filter, the true
    pose at every step, and the robot-position error at every step."""
    rng = np.random.default_rng(seed)
    truth = np.array([1.4, 0.0, math.pi / 2])
    slam = EKFSLAM(tuple(truth), np.diag([0.02 ** 2, 0.02 ** 2, 0.02 ** 2]))     # seeded at home, like initialpose
    errors = []
    for k in range(steps):
        step = (0.0147, 0.0, 0.0105)                    # 1.4 m radius circle, 600 steps = about 2 loops
        c, s = math.cos(truth[2]), math.sin(truth[2])
        truth = truth + [c * step[0], s * step[0], step[2]]
        noisy = (step[0] * 1.05 + rng.normal(0, 0.002), rng.normal(0, 0.002), step[2] * 1.05 + rng.normal(0, 0.002))
        slam.predict(noisy, NOISE)
        if k % 5 == 0:
            for i, m in MARKERS.items():
                r, b, f = expected(truth, m)
                if r < 4.0 and abs(b) < math.radians(35):
                    slam.update(i, (r * (1 + rng.normal(0, 0.02)), b + rng.normal(0, 0.01), f + rng.normal(0, 0.03)),
                                SLAM_SIGMAS)
        errors.append(math.dist(slam.pose[:2], truth[:2]))
    return slam, errors


def test_closed_loop_drive_maps_the_room_and_stays_localized():
    slam, errors = drive()
    found = slam.landmarks()
    assert len(found) >= 6                                            # most markers were seen and mapped
    raw = landmark_errors({i: v[:2] for i, v in found.items()}, MARKERS)
    aligned = landmark_errors({i: v[:2] for i, v in found.items()}, MARKERS, align=True)
    assert np.sqrt(np.mean(np.square(list(raw.values())))) < 0.08    # in the map frame, from the home seed
    assert np.sqrt(np.mean(np.square(list(aligned.values())))) < 0.05
    assert max(errors[-100:]) < 0.15                                  # the robot stays localized
    assert np.allclose(slam.P, slam.P.T) and np.all(np.linalg.eigvalsh(slam.P) > -1e-9)


def test_landmark_errors_align_a_rotated_map():
    true = {1: (0.0, 0.0), 2: (2.0, 0.0), 3: (0.0, 1.0)}
    a = math.radians(30)
    moved = {i: (math.cos(a) * x - math.sin(a) * y + 0.5, math.sin(a) * x + math.cos(a) * y - 0.2)
             for i, (x, y) in true.items()}
    assert max(landmark_errors(moved, true).values()) > 0.3
    assert max(landmark_errors(moved, true, align=True).values()) < 1e-9
