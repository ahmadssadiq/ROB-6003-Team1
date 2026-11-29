"""Reference trajectories for path tracking (plain Python): a dense, evenly spaced path in the map frame,
with the geometry the tracking controllers need.

    path = Path.from_waypoints([(x0, y0), (x1, y1), ...])     # smooth (Catmull-Rom) and resampled every 2 cm
    path = Path(figure_eight(centre, 1.2, 0.6))
    i, e = path.project((x, y), hint=i)     # nearest point, signed cross-track error (m, + = left of the path)
    path.heading(i), path.curvature(i), path.point_at(path.s[i] + lookahead), path.remaining(i)

Units: metres and radians in the map frame.
"""
import math

import numpy as np
import yaml


def catmull_rom(waypoints, samples_per_segment=40):
    """A smooth curve through the waypoints (centripetal Catmull-Rom, end points repeated)."""
    p = np.asarray(waypoints, float)
    p = np.vstack([p[0], p, p[-1]])
    out = []
    for i in range(1, len(p) - 2):
        p0, p1, p2, p3 = p[i - 1], p[i], p[i + 1], p[i + 2]
        t0 = 0.0
        t1 = t0 + max(np.linalg.norm(p1 - p0), 1e-6) ** 0.5
        t2 = t1 + max(np.linalg.norm(p2 - p1), 1e-6) ** 0.5
        t3 = t2 + max(np.linalg.norm(p3 - p2), 1e-6) ** 0.5
        for t in np.linspace(t1, t2, samples_per_segment, endpoint=False):
            a1 = (t1 - t) / (t1 - t0) * p0 + (t - t0) / (t1 - t0) * p1
            a2 = (t2 - t) / (t2 - t1) * p1 + (t - t1) / (t2 - t1) * p2
            a3 = (t3 - t) / (t3 - t2) * p2 + (t - t2) / (t3 - t2) * p3
            b1 = (t2 - t) / (t2 - t0) * a1 + (t - t0) / (t2 - t0) * a2
            b2 = (t3 - t) / (t3 - t1) * a2 + (t - t1) / (t3 - t1) * a3
            out.append((t2 - t) / (t2 - t1) * b1 + (t - t1) / (t2 - t1) * b2)
    out.append(p[-2])
    return np.array(out)


def resample(points, spacing=0.02):
    """Points every `spacing` metres along the polyline."""
    p = np.asarray(points, float)
    s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))])
    at = np.arange(0.0, s[-1], spacing)
    if s[-1] - at[-1] > 1e-9:
        at = np.append(at, s[-1])
    return np.column_stack([np.interp(at, s, p[:, 0]), np.interp(at, s, p[:, 1])])


def figure_eight(centre, half_length, half_width, n=400):
    """A figure-eight (lemniscate of Gerono) around centre, `half_length` along x and `half_width` along y."""
    t = np.linspace(0, 2 * math.pi, n)
    return np.column_stack([centre[0] + half_length * np.sin(t), centre[1] + half_width * np.sin(t) * np.cos(t)])


class Path:
    def __init__(self, points, spacing=0.02):
        self.xy = resample(points, spacing)
        d = np.diff(self.xy, axis=0)
        self.s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(d, axis=1))])
        self.length = float(self.s[-1])
        tangent = np.vstack([d, d[-1:]])
        self.yaw = np.unwrap(np.arctan2(tangent[:, 1], tangent[:, 0]))
        ds = np.maximum(np.gradient(self.s), 1e-9)
        self.kappa = np.gradient(self.yaw) / ds                     # 1/m, + = turning left

    @classmethod
    def from_waypoints(cls, waypoints, spacing=0.02):
        return cls(catmull_rom(waypoints), spacing)

    def heading(self, i):
        return float(math.atan2(math.sin(self.yaw[i]), math.cos(self.yaw[i])))

    def curvature(self, i):
        return float(self.kappa[i])

    def max_curvature_ahead(self, i, distance):
        j = int(np.searchsorted(self.s, self.s[i] + distance))
        return float(np.max(np.abs(self.kappa[i:max(j, i + 1)])))

    def remaining(self, i):
        return self.length - float(self.s[i])

    def point_at(self, s):
        """The path point at arc length s (clamped to the path)."""
        s = min(max(s, 0.0), self.length)
        return float(np.interp(s, self.s, self.xy[:, 0])), float(np.interp(s, self.s, self.xy[:, 1]))

    def project(self, xy, hint=0, window=1.0):
        """Index of the nearest path point and the signed cross-track error (+ = the robot is left of the path).
        Only searches from hint - 0.2 m to hint + window metres, so a path that crosses itself (figure-eight)
        does not make the robot jump to the other branch."""
        lo = int(np.searchsorted(self.s, self.s[hint] - 0.2))
        hi = int(np.searchsorted(self.s, self.s[hint] + window)) + 1
        d = np.linalg.norm(self.xy[lo:hi] - np.asarray(xy, float), axis=1)
        i = lo + int(np.argmin(d))
        t = (math.cos(self.yaw[i]), math.sin(self.yaw[i]))
        rx, ry = xy[0] - self.xy[i, 0], xy[1] - self.xy[i, 1]
        return i, t[0] * ry - t[1] * rx


def load_trajectory(path_file, name):
    """A named trajectory of trajectories.yaml: kind "waypoints" (smooth curve through them) or "figure_eight"."""
    data = yaml.safe_load(open(path_file))["trajectories"]
    if name not in data:
        raise ValueError(f"no trajectory {name!r} in {path_file}; there are {sorted(data)}")
    t = data[name]
    if t["kind"] == "figure_eight":
        return Path(figure_eight(t["centre"], t["half_length"], t["half_width"]))
    return Path.from_waypoints(t["waypoints"])
