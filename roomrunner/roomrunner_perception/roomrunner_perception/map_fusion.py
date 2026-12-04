"""The room map: the overhead camera's grid and the robot's own (ego) floor rays in one persistent grid
(plain Python, no ROS). EXPERIMENTAL (branch experimental/slam-map), used by map_fusion_node.

The overhead camera sees only part of the room and keeps nothing between pictures; the robot's front camera
sees the floor around the robot wherever it drives (floor_detection.py). The room map covers the whole room
(bounds in the map frame, from the wall markers) and combines them:
    overhead layer   the latest overhead grid, resampled onto the room grid; where the overhead camera sees,
                     it is trusted as it is (a fresh, calibrated picture of the whole area)
    ego layer        log-odds per cell: every floor ray lowers the cells it crosses (free floor) and raises
                     its end cell if the floor ended there (an obstacle); clamped, so a cell can change again
    fused            overhead where it sees; elsewhere the ego layer: occupied above OCC, free below FREE,
                     unknown (-1) in between or never seen
Units: m; grid[row, col] with row along y and col along x, cell (0, 0) at origin (as nav_msgs/OccupancyGrid).

    room = RoomMap(bounds=(-3.0, -2.5, 3.0, 2.5), resolution=0.05)
    room.set_overhead(grid, origin, resolution)                 # each /occupancy_grid
    room.add_ray(camera_xy, end_xy, hit)                        # each floor ray
    room.clear_disc(robot_xy, 0.15)                             # where the robot stands is floor
    grid = room.fused()                                         # int8: 0 free, 100 occupied, -1 unknown
"""
import math

import numpy as np

L_FREE, L_OCC = -0.4, 0.85        # log-odds change per ray: a free crossing, an obstacle at the end
L_MIN, L_MAX = -2.0, 3.5          # clamp, so that a cell seen wrongly can still change
FREE, OCC = -0.85, 0.85           # thresholds of the fused grid


class RoomMap:
    def __init__(self, bounds, resolution=0.05):
        xmin, ymin, xmax, ymax = bounds
        self.origin, self.resolution = (float(xmin), float(ymin)), float(resolution)
        self.shape = (int(math.ceil((ymax - ymin) / resolution)), int(math.ceil((xmax - xmin) / resolution)))
        self.log_odds = np.zeros(self.shape)
        self.overhead = np.full(self.shape, -1, np.int8)            # -1: the overhead camera does not see it

    def cell(self, x, y):
        return (int(math.floor((y - self.origin[1]) / self.resolution)),
                int(math.floor((x - self.origin[0]) / self.resolution)))

    def inside(self, cell):
        return 0 <= cell[0] < self.shape[0] and 0 <= cell[1] < self.shape[1]

    def set_overhead(self, grid, origin, resolution):
        """Replace the overhead layer with a new overhead grid (its own origin and resolution): each room
        cell takes the overhead cell under its centre, -1 where the overhead grid does not reach."""
        grid = np.asarray(grid)
        rows, cols = np.indices(self.shape)
        xs = self.origin[0] + (cols + 0.5) * self.resolution
        ys = self.origin[1] + (rows + 0.5) * self.resolution
        r = np.floor((ys - origin[1]) / resolution).astype(int)
        c = np.floor((xs - origin[0]) / resolution).astype(int)
        inside = (r >= 0) & (r < grid.shape[0]) & (c >= 0) & (c < grid.shape[1])
        self.overhead = np.full(self.shape, -1, np.int8)
        self.overhead[inside] = grid[r[inside], c[inside]]

    def add_ray(self, start, end, hit):
        """One floor ray from start to end (map x, y): free along it, an obstacle at end if hit."""
        cells = line_cells(self.cell(*start), self.cell(*end))
        for cell in cells[:-1] if hit else cells:
            if self.inside(cell):
                self.log_odds[cell] = max(L_MIN, self.log_odds[cell] + L_FREE)
        if hit and self.inside(cells[-1]):
            self.log_odds[cells[-1]] = min(L_MAX, self.log_odds[cells[-1]] + L_OCC)

    def clear_disc(self, centre, radius):
        """The robot stands here: floor (it drove over it)."""
        r = int(math.ceil(radius / self.resolution))
        row, col = self.cell(*centre)
        for dr in range(-r, r + 1):
            for dc in range(-r, r + 1):
                if dr * dr + dc * dc <= r * r and self.inside((row + dr, col + dc)):
                    self.log_odds[row + dr, col + dc] = L_MIN

    def ego(self):
        """The ego layer alone as an occupancy grid (0, 100, -1)."""
        grid = np.full(self.shape, -1, np.int8)
        grid[self.log_odds < FREE] = 0
        grid[self.log_odds > OCC] = 100
        return grid

    def fused(self):
        """Overhead where the overhead camera sees, the ego layer elsewhere."""
        grid = self.ego()
        seen = self.overhead >= 0
        grid[seen] = self.overhead[seen]
        return grid

    def save(self, stem):
        """stem.pgm + stem.yaml (the ROS map_server format: occupied black, free white, unknown grey) and
        stem.npz with every layer (for the figures)."""
        grid = self.fused()
        image = np.full(self.shape, 205, np.uint8)
        image[grid == 0], image[grid == 100] = 254, 0
        image = np.flipud(image)                                    # pgm rows run from the top (max y)
        with open(f"{stem}.pgm", "wb") as f:
            f.write(f"P5\n{self.shape[1]} {self.shape[0]}\n255\n".encode())
            f.write(image.tobytes())
        with open(f"{stem}.yaml", "w") as f:
            f.write(f"image: {stem.split('/')[-1]}.pgm\nresolution: {self.resolution}\n"
                    f"origin: [{self.origin[0]}, {self.origin[1]}, 0.0]\nnegate: 0\n"
                    "occupied_thresh: 0.65\nfree_thresh: 0.196\n")
        np.savez(f"{stem}.npz", fused=grid, ego=self.ego(), overhead=self.overhead, log_odds=self.log_odds,
                 origin=np.array(self.origin), resolution=self.resolution)


def line_cells(a, b):
    """Grid cells from a to b (both (row, col)), Bresenham's line, both ends included."""
    (r0, c0), (r1, c1) = a, b
    dr, dc = abs(r1 - r0), abs(c1 - c0)
    sr, sc = (1 if r1 > r0 else -1), (1 if c1 > c0 else -1)
    err, cells = dc - dr, []
    while True:
        cells.append((r0, c0))
        if (r0, c0) == (r1, c1):
            return cells
        e2 = 2 * err
        if e2 > -dr:
            err -= dr
            c0 += sc
        if e2 < dc:
            err += dc
            r0 += sr
