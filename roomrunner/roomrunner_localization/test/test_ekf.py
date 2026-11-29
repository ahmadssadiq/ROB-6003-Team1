"""EKF: prediction, update, gating, start from one marker, and a closed-loop drive past simulated markers."""
import math

import numpy as np
import pytest

from roomrunner_localization.ekf import EKF, expected, wrap

NOISE = [0.1, 0.1, 0.002, 0.002]          # the particle filter's motion_noise (Assignment 04 localization.yaml)
SIGMAS = [0.1, 0.087, 0.1]                # its measurement_sigmas
MARKERS = {10: (3.0, -1.2, math.pi), 11: (3.0, 0.9, math.pi), 16: (-1.9, -2.5, math.pi / 2),
           17: (0.4, -2.5, math.pi / 2), 12: (1.5, 2.5, -math.pi / 2)}


def test_prediction_moves_in_the_robot_frame_and_grows_uncertainty():
    ekf = EKF((1.0, 1.0, math.pi / 2), np.diag([1e-4, 1e-4, 1e-4]))
    ekf.predict((0.5, 0.0, 0.1), NOISE)
    assert ekf.pose == pytest.approx((1.0, 1.5, math.pi / 2 + 0.1))
    assert np.all(np.diag(ekf.P) > 1e-4)
    assert np.allclose(ekf.P, ekf.P.T)


def test_one_good_detection_pulls_the_estimate_and_shrinks_uncertainty():
    truth = (0.0, 0.0, 0.0)
    ekf = EKF((0.2, -0.15, 0.08), np.diag([0.3 ** 2, 0.3 ** 2, 0.2 ** 2]))
    before = math.dist(ekf.pose[:2], truth[:2]), np.trace(ekf.P)
    assert ekf.update(MARKERS[10], expected(truth, MARKERS[10]), SIGMAS)
    assert math.dist(ekf.pose[:2], truth[:2]) < before[0] and np.trace(ekf.P) < before[1]


def test_outlier_is_rejected():
    ekf = EKF((0.0, 0.0, 0.0), np.diag([0.02 ** 2, 0.02 ** 2, 0.02 ** 2]))
    good = expected((0.0, 0.0, 0.0), MARKERS[10])
    flipped = (good[0], good[1], wrap(good[2] + math.pi))              # a marker whose facing came out flipped
    assert not ekf.update(MARKERS[10], flipped, SIGMAS)
    assert ekf.pose == pytest.approx((0.0, 0.0, 0.0))


def test_start_from_a_single_marker():
    truth = (-1.4, -1.0, -math.pi / 2)
    ekf = EKF.from_marker(MARKERS[16], expected(truth, MARKERS[16]), SIGMAS)
    assert ekf.pose == pytest.approx(truth, abs=1e-9)


def test_drive_with_noisy_odometry_and_markers_beats_odometry():
    """A 6 m circle (radius 1 m) inside the room: odometry with a 5 % bias drifts; the EKF stays within a
    few cm of the truth, from the markers that come into the front camera's view as it turns."""
    rng = np.random.default_rng(0)
    truth = np.array([0.0, -1.5, 0.0])
    odom_only = truth.copy()
    ekf = EKF(tuple(truth), np.diag([0.02 ** 2, 0.02 ** 2, 0.02 ** 2]))
    errors_ekf, errors_odom = [], []
    for step in range(300):                                              # 2 cm steps, turning slowly
        delta = np.array([0.02, 0.0, 0.02])
        c, s = math.cos(truth[2]), math.sin(truth[2])
        truth += [c * delta[0] - s * delta[1], s * delta[0] + c * delta[1], delta[2]]
        measured = delta * 1.05 + rng.normal(0, [0.001, 0.001, 0.001])    # biased, noisy odometry
        c, s = math.cos(odom_only[2]), math.sin(odom_only[2])
        odom_only += [c * measured[0] - s * measured[1], s * measured[0] + c * measured[1], measured[2]]
        ekf.predict(tuple(measured), NOISE)
        if step % 5 == 0:                                                # a detection every 10 cm
            for marker in MARKERS.values():
                r, b, f = expected(truth, marker)
                if r < 4.0 and abs(b) < math.radians(35):               # in the front camera's view
                    noisy = (r * (1 + rng.normal(0, 0.02)), b + rng.normal(0, 0.01), f + rng.normal(0, 0.03))
                    ekf.update(marker, noisy, SIGMAS)
        errors_ekf.append(math.dist(ekf.pose[:2], truth[:2]))
        errors_odom.append(math.dist(odom_only[:2], truth[:2]))
    assert max(errors_ekf[-50:]) < 0.06 and errors_odom[-1] > 0.15
