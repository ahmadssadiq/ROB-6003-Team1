"""EKF-SLAM: the robot's pose and the wall markers' positions, estimated together (plain Python, no ROS).
EXPERIMENTAL (branch experimental/slam-map): runs next to the EKF (ekf.py), which stays the default.

The same models as ekf.py and the Assignment 04 particle filter, but the marker map is not given: every
marker id the front camera sees for the first time becomes a landmark in the state.
    state     [x, y, theta, m1x, m1y, m1f, m2x, ...]: the base in the aruco_map frame, then each landmark's
              position and the direction its printed side faces; covariance P (n x n). Units: m, rad.
    predict   one odometry step, as ekf.py: only the robot moves; the robot block of P grows, and the
              robot-landmark correlations turn with it (P_rl = F P_rl).
    update    a marker seen before: the EKF update with the 3 x n Jacobian (robot columns as ekf.py,
              landmark columns the negative of the position ones and +1 for the facing), after the same gate.
    new id    added by the inverse measurement: mx = x + r cos(b + theta), my = y + r sin(b + theta),
              mf = theta + f; its covariance comes from the robot's (Gx) and the measurement's (Gz), and it
              is correlated with the robot (that correlation is what makes it SLAM, not just mapping).
Measurement noise: use values close to the detections' real noise (slam_node slam_sigmas, default
[0.03, 0.02, 0.03]), not the particle filter's generous ones ([0.1, 0.087, 0.1]). With those, a new marker's
position is so uncertain that the filter explains odometry drift by moving the markers rather than correcting
the robot, and the whole map turns with the robot (test drive: 6.5 deg and 20 cm off instead of 2 deg, 4 cm).
Frame: the filter is seeded at a known robot pose (home, from initialpose), so the map is in aruco_map up to
that seed's error. Without a seed the map frame is arbitrary; compare it with the true map after aligning
(landmark_errors with align=True, transform2d.fit_rigid).

    slam = EKFSLAM((x, y, theta), cov)
    slam.predict((dx, dy, dtheta), motion_noise)
    result = slam.update(marker_id, (range, bearing, facing), sigmas)     # "new", True or False (gated)
    slam.landmarks()                                                      # {id: (mx, my, mf, 3 x 3 cov)}
"""
import math

import numpy as np

from roomrunner_localization.ekf import GATE, expected, wrap


class EKFSLAM:
    def __init__(self, pose, cov):
        self.x = np.array(pose, float)
        self.P = np.array(cov, float)
        self.slot = {}                       # marker id -> index of its mx in the state

    @property
    def pose(self):
        return float(self.x[0]), float(self.x[1]), float(self.x[2])

    def landmarks(self):
        return {i: (float(self.x[s]), float(self.x[s + 1]), float(self.x[s + 2]), self.P[s:s + 3, s:s + 3].copy())
                for i, s in self.slot.items()}

    def predict(self, delta, noise):
        """One odometry step (dx, dy, dtheta) in the robot frame; noise [a_t, a_r, s_xy, s_theta] (ekf.py)."""
        dx, dy, dtheta = delta
        a_t, a_r, s_xy, s_theta = noise
        theta = self.x[2]
        c, s = math.cos(theta), math.sin(theta)
        self.x[:3] = self.x[:3] + np.array([c * dx - s * dy, s * dx + c * dy, dtheta])
        self.x[2] = wrap(self.x[2])
        F = np.array([[1.0, 0.0, -s * dx - c * dy], [0.0, 1.0, c * dx - s * dy], [0.0, 0.0, 1.0]])
        V = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
        sigma_xy = a_t * math.hypot(dx, dy) + s_xy
        sigma_theta = a_r * abs(dtheta) + s_theta
        M = np.diag([sigma_xy ** 2, sigma_xy ** 2, sigma_theta ** 2])
        self.P[:3, :3] = F @ self.P[:3, :3] @ F.T + V @ M @ V.T
        self.P[:3, 3:] = F @ self.P[:3, 3:]
        self.P[3:, :3] = self.P[:3, 3:].T

    def update(self, marker_id, measurement, sigmas, gate=GATE):
        """One detection of marker_id: (range, bearing, facing) and sigmas [s_range, s_bearing, s_facing] as
        ekf.py. Returns "new" when it starts a landmark, True when used, False when the gate rejected it."""
        if marker_id not in self.slot:
            self.add_landmark(marker_id, measurement, sigmas)
            return "new"
        s = self.slot[marker_id]
        marker = self.x[s:s + 3]
        r_hat, b_hat, f_hat = expected(self.x[:3], marker)
        dx, dy = marker[0] - self.x[0], marker[1] - self.x[1]
        q = max(dx * dx + dy * dy, 1e-9)
        r_hat = max(r_hat, 1e-6)
        H = np.zeros((3, len(self.x)))
        H[:, :3] = [[-dx / r_hat, -dy / r_hat, 0.0], [dy / q, -dx / q, -1.0], [0.0, 0.0, -1.0]]
        H[:, s:s + 3] = [[dx / r_hat, dy / r_hat, 0.0], [-dy / q, dx / q, 0.0], [0.0, 0.0, 1.0]]
        r, b, f = measurement
        R = measurement_noise(r, sigmas)
        nu = np.array([r - r_hat, wrap(b - b_hat), wrap(f - f_hat)])
        S = H @ self.P @ H.T + R
        if float(nu @ np.linalg.solve(S, nu)) > gate:
            return False
        K = self.P @ H.T @ np.linalg.inv(S)
        self.x = self.x + K @ nu
        self.x[2] = wrap(self.x[2])
        for t in self.slot.values():
            self.x[t + 2] = wrap(self.x[t + 2])
        I_KH = np.eye(len(self.x)) - K @ H
        self.P = I_KH @ self.P @ I_KH.T + K @ R @ K.T          # Joseph form: stays symmetric
        return True

    def add_landmark(self, marker_id, measurement, sigmas):
        """A new marker at the inverse measurement, correlated with the robot."""
        r, b, f = measurement
        x, y, theta = self.x[:3]
        a = b + theta
        c, s = math.cos(a), math.sin(a)
        landmark = np.array([x + r * c, y + r * s, wrap(theta + f)])
        Gx = np.array([[1.0, 0.0, -r * s], [0.0, 1.0, r * c], [0.0, 0.0, 1.0]])     # d landmark / d robot
        Gz = np.array([[c, -r * s, 0.0], [s, r * c, 0.0], [0.0, 0.0, 1.0]])         # d landmark / d (r, b, f)
        n = len(self.x)
        P = np.zeros((n + 3, n + 3))
        P[:n, :n] = self.P
        P[n:, n:] = Gx @ self.P[:3, :3] @ Gx.T + Gz @ measurement_noise(r, sigmas) @ Gz.T
        P[n:, :n] = Gx @ self.P[:3, :]
        P[:n, n:] = P[n:, :n].T
        self.x, self.P = np.concatenate([self.x, landmark]), P
        self.slot[marker_id] = n


def measurement_noise(r, sigmas):
    s_r, s_b, s_f = sigmas
    return np.diag([(s_r * r) ** 2, s_b ** 2, (s_f * r) ** 2])


def landmark_errors(estimated, true, align=False):
    """Position error (m) of each landmark seen in both {id: (x, y, ...)} maps. align=True first moves the
    estimated map onto the true one with the best rigid transform (the map frame of an unseeded SLAM run is
    arbitrary). Returns {id: error}."""
    ids = sorted(set(estimated) & set(true))
    est = np.array([estimated[i][:2] for i in ids], float)
    ref = np.array([true[i][:2] for i in ids], float)
    if align and len(ids) >= 2:
        from roomrunner_localization.transform2d import fit_rigid
        T = fit_rigid(ref, est)              # T_true_estimated: true ~ T estimated
        est = (T[:2, :2] @ est.T).T + T[:2, 2]
    return {i: float(np.hypot(*(e - t))) for i, e, t in zip(ids, est, ref)}
