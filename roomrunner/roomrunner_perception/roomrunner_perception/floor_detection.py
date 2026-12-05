"""The robot's own (ego) view of obstacles, from its front camera: where the floor ends (plain Python, no ROS).
EXPERIMENTAL (branch experimental/slam-map), used by map_fusion_node for the fused room map.

The robot has no depth sensor. The front camera looks along the floor, so in each image column the floor runs
up from the bottom of the picture until something stands on it: that first non-floor pixel is where the
obstacle touches the floor (its contact point). A floor pixel's position on the floor follows from the
camera's pose (the same ray-floor cut as the overhead camera, overhead_camera.OverheadCamera.to_map). So each
column gives a ray: free floor from the camera up to the contact point, and an obstacle there; or free floor
up to max_range if the column is floor all the way.

    camera = front_camera(K, T_map_camera)                   # the front camera's pose in the map frame
    mask = column_floor_mask(image)                         # which pixels look like the floor ahead
    rays = floor_rays(mask, camera, max_range=1.2)          # [(end (x, y), hit), ...] in the map frame

Two floor masks: floor_mask compares every pixel with one floor patch at the bottom of the picture; it calls
far floor "not floor" when the light changes across the room (in the simulator half of its hits were false).
column_floor_mask walks up each column and compares each pixel with the floor just below it, so slow changes
in brightness pass and only an edge (a box, a wall, a cube) stops the floor (4 % false hits). The node uses it.

Frames: map (x, y on the floor, z up, m). T_map_camera is the OpenCV camera frame (x right, y down, z along the
optical axis) in map, from the robot pose and the base -> camera transform, with the floor at z = 0.
Limits (say so in the report): the simulator's camera is 7.9 cm above the floor (measured in MuJoCo: base body
4.9 cm + camera 3 cm), so one image row 1 m ahead covers about 4 cm of floor and 1.5 m ahead about 8 cm; beyond max_range the rows are too few to trust.
Something higher than the lens and not touching the floor (a table top) is not seen.
"""
import math

import cv2
import numpy as np

from roomrunner_perception.overhead_camera import OverheadCamera


def front_camera(K, T_map_camera):
    """An OverheadCamera (any camera with a pose works) for the front camera: X_camera = R X_map + t."""
    R_map_camera, position = T_map_camera[:3, :3], T_map_camera[:3, 3]
    R = R_map_camera.T
    rvec, _ = cv2.Rodrigues(R)
    return OverheadCamera(K=K, rvec=rvec.ravel(), tvec=-R @ position)


def reference_colour(image, rows=(0.88, 0.98), cols=(0.35, 0.65)):
    """Mean and spread (Lab) of a patch at the bottom middle of the picture: the floor just ahead of the robot."""
    h, w = image.shape[:2]
    patch = cv2.cvtColor(image[int(rows[0] * h):int(rows[1] * h), int(cols[0] * w):int(cols[1] * w)],
                         cv2.COLOR_RGB2LAB).reshape(-1, 3).astype(float)
    return patch.mean(axis=0), patch.std(axis=0)


def floor_mask(image, reference, k=3.0, min_diff=12.0):
    """True where a pixel looks like the reference floor: within max(k * spread, min_diff) of its mean in
    each Lab channel (after a small blur against the floor's noise)."""
    mean, spread = reference
    lab = cv2.cvtColor(cv2.GaussianBlur(image, (5, 5), 0), cv2.COLOR_RGB2LAB).astype(float)
    limit = np.maximum(k * spread, min_diff)
    mask = np.all(np.abs(lab - mean) <= limit, axis=2).astype(np.uint8)
    return cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)).astype(bool)


def column_floor_mask(image, rows=(0.88, 0.98), max_diff=10.0, alpha=0.2):
    """True where a pixel looks like the floor just below it in its column. Each column starts from the mean
    Lab colour of its bottom rows (the floor right ahead) and walks upwards: a pixel within max_diff of that
    running floor colour (in every Lab channel) is floor and updates it (running mean, weight alpha)."""
    lab = cv2.cvtColor(cv2.GaussianBlur(image, (5, 5), 0), cv2.COLOR_RGB2LAB).astype(float)
    h = lab.shape[0]
    running = lab[int(rows[0] * h):int(rows[1] * h)].mean(axis=0)          # one floor colour per column
    mask = np.zeros(lab.shape[:2], bool)
    for v in range(h - 1, -1, -1):
        floor = np.abs(lab[v] - running).max(axis=1) <= max_diff
        mask[v] = floor
        running[floor] = (1 - alpha) * running[floor] + alpha * lab[v][floor]
    return mask


def floor_rays(mask, camera, max_range=1.2, step=8, min_run=4):
    """One ray every `step` image columns: [((x, y) end in the map frame, hit), ...]. hit=True: the floor ends
    there (an obstacle touches the floor); hit=False: floor all the way to max_range. Columns whose nearest
    floor is not floor (the robot faces something right in front) give a hit at that nearest point."""
    h, w = mask.shape
    base = np.array(camera.centre[:2])
    horizon = horizon_row(camera, max_range, w, h)
    rays = []
    for u in range(step // 2, w, step):
        column = mask[:, u]
        end, hit = None, False
        run = 0
        for v in range(h - 1, horizon - 1, -1):              # from the bottom of the picture upwards
            run = run + 1 if not column[v] else 0
            if run >= min_run:
                end, hit = (u, v + min_run - 1), True        # the lowest non-floor pixel: the contact point
                break
        if end is None:
            end = (u, horizon)
        x, y = camera.to_map(end, 0.0)
        distance = math.hypot(x - base[0], y - base[1])
        if not hit or distance > max_range:                   # cap: farther points are too coarse to trust
            direction = (np.array([x, y]) - base) / max(distance, 1e-9)
            x, y = base + direction * min(distance, max_range)
            hit = hit and distance <= max_range
        rays.append(((float(x), float(y)), hit))
    return rays


def horizon_row(camera, max_range, width, height):
    """The highest image row worth scanning: where a floor point max_range ahead of the camera appears."""
    ahead = camera.R.T @ np.array([0.0, 0.0, 1.0])            # optical axis in the map frame
    flat = ahead[:2] / max(np.hypot(*ahead[:2]), 1e-9)
    point = camera.centre[:2] + flat * max_range
    _, v = camera.to_pixel(tuple(point), 0.0)
    return int(np.clip(math.floor(v), 0, height - 1))
