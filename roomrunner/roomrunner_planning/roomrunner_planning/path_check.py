"""Is the path ahead still free? (plain Python, no ROS). EXPERIMENTAL (branch experimental/slam-map).

With the fused room map (map:=fused), the robot's front camera can find an obstacle the overhead camera never
saw, after the path was planned. mission_fsm then checks the path while driving and plans again if it is
blocked (fsm event path_blocked).

    blocked = path_blocked(grid, origin, resolution, points, robot_xy, radius=0.2, horizon=1.5)

grid: occupancy grid[row, col] (nav_msgs/OccupancyGrid order: row along y, col along x; >= 50 occupied,
-1 unknown counts as free here, since A* already allowed it). origin: map (x, y) of cell (0, 0), m.
points: the path [(x, y), ...] in map. Only the part ahead of the robot (from the path point nearest to it)
and within `horizon` m along the path is checked: the camera sees about 1.2 m ahead, and what is behind does
not matter. radius: m around each path point that must be free (the base is 0.15 m in radius; A* keeps
known obstacles 0.30 m away, so only new obstacles come this close).
"""
import math

import numpy as np


def path_blocked(grid, origin, resolution, points, robot_xy, radius=0.2, horizon=1.5):
    grid = np.asarray(grid)
    if len(points) == 0:
        return False
    nearest = min(range(len(points)), key=lambda i: math.dist(points[i], robot_xy))
    r = int(math.ceil(radius / resolution))
    travelled, previous = 0.0, robot_xy
    for point in points[nearest:]:
        travelled += math.dist(previous, point)
        previous = point
        if travelled > horizon:
            break
        row = int(math.floor((point[1] - origin[1]) / resolution))
        col = int(math.floor((point[0] - origin[0]) / resolution))
        window = grid[max(0, row - r):row + r + 1, max(0, col - r):col + r + 1]
        if window.size == 0:
            continue
        rows, cols = np.nonzero(window >= 50)
        for dr, dc in zip(rows + max(0, row - r) - row, cols + max(0, col - r) - col):
            if (dr * dr + dc * dc) * resolution * resolution <= radius * radius:
                return True
    return False
