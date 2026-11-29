"""Extended Kalman filter for the robot's pose from odometry and wall-marker detections (plain Python, no ROS).

It uses the same models as the Assignment 04 particle filter, so the two can be compared fairly (E1):
    state     (x, y, theta) of the base in the aruco_map frame, with a 3 x 3 covariance P
    predict   one odometry step (dx, dy, dtheta) in the robot's frame at the start of the step:
                  x += cos(theta) dx - sin(theta) dy,  y += sin(theta) dx + cos(theta) dy,  theta += dtheta
              noise per step (as the particle filter's motion_noise [a_t, a_r, s_xy, s_theta]):
                  sigma_xy = a_t * distance + s_xy,  sigma_theta = a_r * |dtheta| + s_theta
    measure   one marker at (mx, my) facing mf (the direction its printed side faces, map frame):
                  range   = sqrt((mx - x)^2 + (my - y)^2)
                  bearing = atan2(my - y, mx - x) - theta
                  facing  = mf - theta
              noise (as the particle filter's measurement_sigmas [s_range, s_bearing, s_facing]):
                  s_range * range,  s_bearing,  s_facing * range
    update    the standard EKF update, after a gate: a detection whose Mahalanobis distance is above the
              chi-square 99.9 % limit for 3 values (16.3) is rejected as an outlier (wrong id, flipped facing).

    ekf = EKF((x, y, theta), cov)            # or EKF.from_marker(...) from a single detection
    ekf.predict((dx, dy, dtheta), motion_noise)
    accepted = ekf.update(marker, (range, bearing, facing), sigmas)
Units: metres and radians.
"""
import math

import numpy as np

GATE = 16.27          # chi-square, 3 degrees of freedom, 99.9 %


def wrap(angle):
    return math.atan2(math.sin(angle), math.cos(angle))


def expected(state, marker):
    """(range, bearing, facing) of a marker (mx, my, mf) seen from state (x, y, theta)."""
    x, y, theta = state
    mx, my, mf = marker
    return math.hypot(mx - x, my - y), wrap(math.atan2(my - y, mx - x) - theta), wrap(mf - theta)


class EKF:
    def __init__(self, pose, cov):
        self.x = np.array(pose, float)
        self.P = np.array(cov, float)

    @classmethod
    def from_marker(cls, marker, measurement, sigmas):
        """Start from one detection: the marker's facing gives the heading, its range and bearing the position.
        The covariance is generous (a single far detection is not very precise)."""
        mx, my, mf = marker
        r, b, f = measurement
        theta = wrap(mf - f)
        x, y = mx - r * math.cos(b + theta), my - r * math.sin(b + theta)
        s_r, s_b, s_f = sigmas
        pos = (s_r * r + r * s_b) * 3 + 0.05
        return cls((x, y, theta), np.diag([pos ** 2, pos ** 2, (3 * s_f * r + 0.05) ** 2]))

    @property
    def pose(self):
        return float(self.x[0]), float(self.x[1]), float(self.x[2])

    def predict(self, delta, noise):
        dx, dy, dtheta = delta
        a_t, a_r, s_xy, s_theta = noise
        theta = self.x[2]
        c, s = math.cos(theta), math.sin(theta)
        self.x = self.x + np.array([c * dx - s * dy, s * dx + c * dy, dtheta])
        self.x[2] = wrap(self.x[2])
        F = np.array([[1.0, 0.0, -s * dx - c * dy], [0.0, 1.0, c * dx - s * dy], [0.0, 0.0, 1.0]])
        V = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])           # d state / d (dx, dy, dtheta)
        sigma_xy = a_t * math.hypot(dx, dy) + s_xy
        sigma_theta = a_r * abs(dtheta) + s_theta
        M = np.diag([sigma_xy ** 2, sigma_xy ** 2, sigma_theta ** 2])
        self.P = F @ self.P @ F.T + V @ M @ V.T

    def update(self, marker, measurement, sigmas, gate=GATE):
        """One marker detection. Returns True if it was used, False if the gate rejected it."""
        mx, my, _ = marker
        r_hat, b_hat, f_hat = expected(self.x, marker)
        dx, dy = mx - self.x[0], my - self.x[1]
        q = max(dx * dx + dy * dy, 1e-9)
        H = np.array([[-dx / r_hat, -dy / r_hat, 0.0],
                      [dy / q, -dx / q, -1.0],
                      [0.0, 0.0, -1.0]])
        r, b, f = measurement
        s_r, s_b, s_f = sigmas
        R = np.diag([(s_r * r) ** 2, s_b ** 2, (s_f * r) ** 2])
        nu = np.array([r - r_hat, wrap(b - b_hat), wrap(f - f_hat)])
        S = H @ self.P @ H.T + R
        if float(nu @ np.linalg.solve(S, nu)) > gate:
            return False
        K = self.P @ H.T @ np.linalg.inv(S)
        self.x = self.x + K @ nu
        self.x[2] = wrap(self.x[2])
        I_KH = np.eye(3) - K @ H
        self.P = I_KH @ self.P @ I_KH.T + K @ R @ K.T                            # Joseph form: stays symmetric
        return True
