"""Path-tracking ("lane following") controllers for the LeKiwi base (plain Python, no ROS).

Each controller turns the robot pose (x, y, yaw in the map) and the reference Path (trajectory.py) into a
body-frame command (forward m/s, left m/s, turn rad/s), the same as controller.velocity_command.

    pure_pursuit   car-like: drive forward, steer toward the path point `lookahead` metres ahead.
                   curvature = 2 sin(alpha) / lookahead, alpha = bearing of that point; turn = v * curvature
    stanley        car-like: turn = k_heading * (heading error - atan(k_cross * e / (v + v_soft)))
                   heading error = path heading - yaw, e = cross-track error (+ = left of the path)
    holonomic      uses the omni base: velocity along the path tangent plus a sideways correction
                   -k_cross * e toward the path, and turns to the path heading with k_heading.

Speed (all three): v = min(max_speed, sqrt(max_lateral_accel / |curvature ahead|), stop_gain * distance to the end),
so the robot slows down in tight curves and stops at the end.
"""
import math

from roomrunner_control.controller import wrap

DEFAULTS = dict(max_speed=0.15, max_turn=1.0, max_lateral_accel=0.08, stop_gain=1.0, lookahead=0.30,
                k_heading=1.5, k_cross=2.0, v_soft=0.05, preview=0.4)
CONTROLLERS = ("pure_pursuit", "stanley", "holonomic")


def speed(path, i, p):
    kappa = path.max_curvature_ahead(i, p["preview"])
    v_curve = math.sqrt(p["max_lateral_accel"] / kappa) if kappa > 1e-6 else p["max_speed"]
    return max(0.0, min(p["max_speed"], v_curve, p["stop_gain"] * path.remaining(i)))


def to_body(yaw, vx, vy):
    return math.cos(yaw) * vx + math.sin(yaw) * vy, -math.sin(yaw) * vx + math.cos(yaw) * vy


def clip(value, limit):
    return max(-limit, min(limit, value))


def pure_pursuit(pose, path, i, e, p):
    x, y, yaw = pose
    v = speed(path, i, p)
    tx, ty = path.point_at(path.s[i] + p["lookahead"])
    alpha = wrap(math.atan2(ty - y, tx - x) - yaw)
    distance = max(math.hypot(tx - x, ty - y), 1e-6)
    return v, 0.0, clip(v * 2 * math.sin(alpha) / distance, p["max_turn"])


def stanley(pose, path, i, e, p):
    v = speed(path, i, p)
    heading_error = wrap(path.heading(i) - pose[2])
    return v, 0.0, clip(p["k_heading"] * (heading_error - math.atan2(p["k_cross"] * e, v + p["v_soft"])), p["max_turn"])


def holonomic(pose, path, i, e, p):
    v = speed(path, i, p)
    h = path.heading(i)
    lateral = clip(-p["k_cross"] * e, p["max_speed"])                 # toward the path, along its left normal
    vx, vy = v * math.cos(h) - lateral * math.sin(h), v * math.sin(h) + lateral * math.cos(h)
    forward, left = to_body(pose[2], vx, vy)
    return forward, left, clip(p["k_heading"] * wrap(h - pose[2]), p["max_turn"])


def command(name, pose, path, i, e, params=None):
    p = dict(DEFAULTS, **(params or {}))
    return {"pure_pursuit": pure_pursuit, "stanley": stanley, "holonomic": holonomic}[name](pose, path, i, e, p)


class Tracker:
    """Keeps the nearest-point index between steps: tracker.step(pose) -> (command, cross-track error, done).
    First it turns on the spot to the path's start heading (within align_tolerance), then it tracks."""

    def __init__(self, path, controller="pure_pursuit", params=None, end_tolerance=0.05,
                 align_tolerance=math.radians(10)):
        if controller not in CONTROLLERS:
            raise ValueError(f"controller must be one of {CONTROLLERS}")
        self.path, self.controller, self.params = path, controller, params or {}
        self.index, self.end_tolerance, self.align_tolerance = 0, end_tolerance, align_tolerance
        self.aligned = False

    def step(self, pose):
        self.index, e = self.path.project(pose[:2], self.index)
        if not self.aligned:
            error = wrap(self.path.heading(self.index) - pose[2])
            if abs(error) > self.align_tolerance:
                p = dict(DEFAULTS, **self.params)
                return (0.0, 0.0, clip(p["k_heading"] * error, p["max_turn"])), e, False
            self.aligned = True
        end = self.path.xy[-1]
        done = self.path.remaining(self.index) < self.end_tolerance and math.dist(pose[:2], end) < 2 * self.end_tolerance
        if done:
            return (0.0, 0.0, 0.0), e, True
        return command(self.controller, pose, self.path, self.index, e, self.params), e, False
