"""Where a cuboid is in the robot's base frame, from the wrist camera with the arm folded (the travel pose).

The base's wall-marker localization is good to about 10-15 cm; ACT needs the cuboid within a few cm of where it
was trained (il_pick.yaml: x 0.17-0.30 m, |y| <= 0.12 m). The wrist camera sees the floor in front of the robot
while the arm is folded, always from the same place, so a floor homography (pixel -> base frame x, y on the
floor), measured once with calibrate_wrist.py, gives the cuboid's position relative to the base directly.
Plain Python (no ROS). Units: metres; pixels of the 640 x 480 wrist picture.
"""
import math

import cv2
import numpy as np


def colour_mask(image, low, high):
    """Pixels inside an HSV range (OpenCV units); a hue range with low > high wraps around 0 (red)."""
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    if low[0] <= high[0]:
        return cv2.inRange(hsv, tuple(low), tuple(high))
    return (cv2.inRange(hsv, (low[0], low[1], low[2]), (179, high[1], high[2]))
            | cv2.inRange(hsv, (0, low[1], low[2]), (high[0], high[1], high[2])))


def find_blob(image, low, high, min_area=300):
    """Centre (u, v) in pixels and area of the largest blob of that colour, or None."""
    mask = cv2.morphologyEx(colour_mask(image, low, high), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    count, _, stats, centres = cv2.connectedComponentsWithStats(mask)
    if count < 2:
        return None
    best = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    if stats[best, cv2.CC_STAT_AREA] < min_area:
        return None
    return float(centres[best][0]), float(centres[best][1]), int(stats[best, cv2.CC_STAT_AREA])


def to_base(H, u, v):
    """Base-frame floor point (x, y) of pixel (u, v) through the homography H (3 x 3)."""
    p = np.asarray(H, float) @ np.array([u, v, 1.0])
    return float(p[0] / p[2]), float(p[1] / p[2])


def fit_homography(pixels, points):
    """H from 4 or more (u, v) pixels and their base-frame floor points (x, y); and the fit error (m, RMS)."""
    H, _ = cv2.findHomography(np.asarray(pixels, np.float64), np.asarray(points, np.float64), 0)
    errors = [math.dist(to_base(H, u, v), p) for (u, v), p in zip(pixels, points)]
    return H, float(np.sqrt(np.mean(np.square(errors))))


def correction(cuboid, standoff):
    """The base move (forward m, left m, turn rad, in the base frame now) that puts the cuboid at
    (standoff, 0): turn to face it, then stand standoff short of it."""
    ax, ay = cuboid
    turn = math.atan2(ay, ax)
    distance = math.hypot(ax, ay) - standoff
    return distance * math.cos(turn), distance * math.sin(turn), turn


def find_blob_box(image, low, high, min_area=150):
    """(left, top, width, height) in pixels of the largest blob of that colour, or None."""
    mask = cv2.morphologyEx(colour_mask(image, low, high), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    count, _, stats, _ = cv2.connectedComponentsWithStats(mask)
    if count < 2:
        return None
    best = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    if stats[best, cv2.CC_STAT_AREA] < min_area:
        return None
    return tuple(int(v) for v in stats[best, :4])


def floor_point_ahead(u, v, K, dist, camera_x, camera_height, pitch):
    """Base-frame floor point (x ahead, y left; m) seen at pixel (u, v) by a forward camera camera_height above
    the floor at camera_x ahead of the base centre, tilted up by pitch (rad). None above the horizon."""
    x, y = cv2.undistortPoints(np.array([[[u, v]]], np.float64), np.asarray(K, float), np.asarray(dist, float))[0, 0]
    below = math.atan(y) - pitch                         # angle below the horizontal
    if below <= 0.01:
        return None
    ahead = camera_height / math.tan(below)              # along the floor, from below the lens
    return camera_x + ahead, -x * math.hypot(ahead, camera_height) / math.hypot(1.0, y)   # x right in the image


def cube_ahead(box, image_height, K, dist, camera_x, camera_height, pitch, cube_size=0.03):
    """Where a cube is from the front camera: its bottom edge (middle column) is on the floor, its centre half a
    cube further. Returns (x, y, too_close): too_close when the bottom edge is cut by the picture's edge (the
    cube is nearer than the camera can see its foot), then x is only an upper bound."""
    left, top, width, height = box
    bottom = top + height - 1
    point = floor_point_ahead(left + width / 2, bottom, K, dist, camera_x, camera_height, pitch)
    if point is None:
        return None
    return point[0] + cube_size / 2, point[1], bottom >= image_height - 3
