"""One overhead frame -> object poses, the robot pose and the occupancy grid. Plain Python (no ROS), so the
whole pipeline can be tested on synthetic pictures (synthetic.py) and tried on saved photos (overhead_debug).

    camera = OverheadCamera(...)                       # overhead_camera.py
    result = process_frame(frame, camera, detector, objects_cfg, grid_cfg, empty_floor, robot_pose)
    result["objects"]   [{"name", "kind", "tag_id", "x", "y", "yaw", "height", "confidence"}, ...]   map frame,
                        m and rad: tagged objects (tag_id >= 0) and colour cuboids (tag_id -1, colour_objects.py)
    result["robot"]     (x, y, yaw) of the robot-top tag, or None (the robot has no tag: robot_tag null)

robot_pose: where the robot is by its own localization (wall markers, /robot_pose, map frame), or None. It is
not in the empty-floor picture, so its footprint is cleared from the grid and colour blobs on it are ignored:
around the robot tag when there is one, else around robot_pose.
    result["grid"]      int8 array, row = y, col = x: 0 free, 100 occupied, -1 not seen
    result["seen"]      sorted ids of every tag in the picture
    result["obstacles"] [{"x", "y", "size_x", "size_y", "cells"}, ...]: each obstacle as a box in the map frame
                        (obstacle_boxes), without the robot and the colour cuboids

objects_cfg is objects.yaml; grid_cfg is the grid section of overhead_camera.yaml.
"""
import math

import cv2
import numpy as np

from roomrunner_perception.colour_objects import find_colour_objects, foreground_mask
from roomrunner_perception.overhead_geometry import obstacle_mask, occupancy_from_mask


class Detector:
    """ArUco detector that works with OpenCV 4.6 (Ubuntu 24.04's python3-opencv) and with 4.7 and newer,
    whose ArUco API changed. Sub-pixel corners, as in the Assignment 04 detector."""

    def __init__(self, dictionary="DICT_4X4_50"):
        aruco = cv2.aruco
        self.dictionary = aruco.getPredefinedDictionary(getattr(aruco, dictionary))
        new_api = hasattr(aruco, "ArucoDetector")
        self.parameters = aruco.DetectorParameters() if new_api else aruco.DetectorParameters_create()
        self.parameters.cornerRefinementMethod = aruco.CORNER_REFINE_SUBPIX
        self.detector = aruco.ArucoDetector(self.dictionary, self.parameters) if new_api else None

    def detect(self, frame):
        """{tag id: 4x2 corner pixels} of every tag in the frame."""
        if self.detector is not None:
            corners, ids, _ = self.detector.detectMarkers(frame)
        else:
            corners, ids, _ = cv2.aruco.detectMarkers(frame, self.dictionary, parameters=self.parameters)
        return {} if ids is None else {int(i): c.reshape(4, 2) for c, i in zip(corners, ids.ravel())}


def make_detector(dictionary="DICT_4X4_50"):
    return Detector(dictionary)


def marker_image(dictionary, tag_id, side):
    """Printable tag image (side x side pixels) with either OpenCV API."""
    aruco = cv2.aruco
    if hasattr(aruco, "generateImageMarker"):
        return aruco.generateImageMarker(dictionary, tag_id, side)
    return aruco.drawMarker(dictionary, tag_id, side)


def mark_disc(grid, origin, resolution, x, y, radius, value):
    """Set the cells within radius (m) of map point (x, y) to value."""
    rows, cols = grid.shape
    ys = origin[1] + (np.arange(rows) + 0.5) * resolution
    xs = origin[0] + (np.arange(cols) + 0.5) * resolution
    gx, gy = np.meshgrid(xs, ys)
    grid[(gx - x) ** 2 + (gy - y) ** 2 <= radius ** 2] = value
    return grid


def clear_disc(grid, origin, resolution, x, y, radius):
    """Mark the cells within radius (m) of map point (x, y) as free. Used for the robot's own footprint: the
    robot is not in the empty-floor picture, so without this it would be an obstacle on its own start."""
    return mark_disc(grid, origin, resolution, x, y, radius, 0)


def clear_robot_blob(grid, origin, resolution, x, y, radius, max_size=0.75, search_radius=None, min_side=0.3):
    """Clear the robot from the grid: the disc of radius (m) around (x, y), and the one group of touching
    occupied cells that is robot-sized (no longer than max_size m on either side), reaches within
    search_radius (m, default radius) of (x, y) and has its centre nearest to it. The robot's body (and its
    arm, which the camera sees shifted outwards by its height) is one such group, so it is cleared whole even
    when the pose is off by up to about search_radius; a wall or a long obstacle next to the robot is not
    removed. A group that only reaches the search ring (not the radius disc) must also be robot-shaped: its
    shorter side at least min_side m (the base is ~0.3 m round; a long thin box is not the robot) and not cut
    off by the grid's edge (12-10: the robot's trailing cables at the picture's edge were taken for it).
    Among the candidates in the search ring the biggest wins (the body), not the nearest.
    Returns the (x, y) centre of the cleared group's cells (the robot as the camera sees it) or None."""
    occupied = (np.asarray(grid) == 100).astype(np.uint8)
    disc = np.zeros_like(occupied)
    mark_disc(disc, origin, resolution, x, y, radius if search_radius is None else max(radius, search_radius), 1)
    count, labels, stats, centres = cv2.connectedComponentsWithStats(occupied, connectivity=8)
    best, centre, best_score = None, None, None
    near = np.zeros_like(occupied)
    mark_disc(near, origin, resolution, x, y, radius, 1)
    close = set(np.unique(labels[(near > 0) & (occupied > 0)])) - {0}
    for label in set(np.unique(labels[(disc > 0) & (occupied > 0)])) - {0}:
        _, _, width, height, _ = stats[label]
        if max(width, height) * resolution > max_size:
            continue
        left, top = stats[label][0], stats[label][1]
        cut = left == 0 or top == 0 or left + width >= occupied.shape[1] or top + height >= occupied.shape[0]
        shaped = min(width, height) * resolution >= min_side and not cut
        if label not in close and not shaped:
            continue
        cx = origin[0] + (centres[label][0] + 0.5) * resolution
        cy = origin[1] + (centres[label][1] + 0.5) * resolution
        score = (shaped, stats[label][4])        # a robot-shaped group first, then the biggest
        if best is None or score > best_score:
            best, centre, best_score = label, (cx, cy), score
    if best is not None:
        grid[labels == best] = 0
    clear_disc(grid, origin, resolution, x, y, radius)
    # report the body only when it is a whole robot-shaped group: a piece cut by the picture's edge (the robot
    # half out of view) jumped by 20-40 cm between pictures of a robot standing still (12-10)
    return centre if best is not None and best_score[0] else None


def base_from_tag(tag_pose, offset):
    """The robot's base pose (x, y, yaw) from the robot-top tag's pose. The tag's x axis points along the
    robot's forward direction; offset = (x, y) of the tag's centre in the base frame (m), for a tag that
    cannot sit at the base centre (the arm is in the way)."""
    x, y, yaw = tag_pose
    dx, dy = offset
    return x - math.cos(yaw) * dx + math.sin(yaw) * dy, y - math.sin(yaw) * dx - math.cos(yaw) * dy, yaw


def robot_xy(robot, objects_cfg):
    """Where to ignore colour blobs: the robot's own coloured parts (and a cuboid it holds) are not objects
    on the floor. Returns ((x, y), radius) or None."""
    if robot is None:
        return None
    return (robot[0], robot[1]), float(objects_cfg.get("robot_colour_radius", 0.0))


def drop_specks(grid, resolution, min_area=0.015):
    """Clear the groups of touching occupied cells smaller than min_area (m^2, about 12 x 12 cm): carpet texture
    and light changes against the empty-floor picture, not obstacles. obstacle_boxes() already ignores them, but
    they were left in the grid A* plans on, where each grows by the robot's radius (12-10: 35 such specks closed
    the way to the violet cuboid). Returns the number of cells cleared."""
    occupied = (np.asarray(grid) == 100).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(occupied, connectivity=8)
    small = [label for label in range(1, count) if stats[label, cv2.CC_STAT_AREA] * resolution ** 2 < min_area]
    cleared = np.isin(labels, small)
    grid[cleared] = 0
    return int(cleared.sum())


def obstacle_boxes(grid, origin, resolution, min_area=0.015, objects=()):
    """The obstacles of an occupancy grid as boxes in the map (wall-marker, ArUco) frame: each group of
    touching occupied cells (value 100) becomes {"x", "y": centre (m), "size_x", "size_y": extent (m),
    "cells": number of cells}, the boxes axis-aligned in the map frame. Left out: groups smaller than
    min_area (m^2, about 12 x 12 cm: a tag card on the floor, stray cells) and groups that contain one of
    objects ((x, y) of the tray, cuboids: objects, not obstacles)."""
    occupied = (np.asarray(grid) == 100).astype(np.uint8)
    count, _, stats, _ = cv2.connectedComponentsWithStats(occupied, connectivity=8)
    boxes = []
    for col, row, width, height, cells in stats[1:]:            # label 0 is the background
        if cells * resolution * resolution < min_area:
            continue
        x0, y0 = origin[0] + col * resolution, origin[1] + row * resolution
        if any(x0 <= ox <= x0 + width * resolution and y0 <= oy <= y0 + height * resolution for ox, oy in objects):
            continue
        boxes.append({"x": x0 + width * resolution / 2, "y": y0 + height * resolution / 2,
                      "size_x": width * resolution, "size_y": height * resolution, "cells": int(cells)})
    return sorted(boxes, key=lambda b: (round(b["x"], 2), round(b["y"], 2)))


def process_frame(frame, camera, detector, objects_cfg, grid_cfg, empty_floor=None, robot_pose=None):
    tags = {int(k): v for k, v in objects_cfg["tags"].items()}
    robot_tag = objects_cfg.get("robot_tag")                 # None: the robot has no tag
    seen = detector.detect(frame)

    objects, robot = [], None
    for tag_id, corners in sorted(seen.items()):
        if robot_tag is not None and tag_id == int(robot_tag):
            tag = camera.tag_pose(corners, float(objects_cfg.get("robot_tag_height", 0.0)))
            robot = base_from_tag(tag, objects_cfg.get("robot_tag_offset", (0.0, 0.0)))
        elif tag_id in tags:
            info = tags[tag_id]
            height = float(info.get("height", 0.0))
            x, y, yaw = camera.tag_pose(corners, height)
            objects.append({"name": info["name"], "kind": info["kind"], "tag_id": tag_id, "x": x, "y": y,
                            "yaw": yaw, "height": height, "confidence": 1.0})
    footprint = robot if robot is not None else robot_pose
    if objects_cfg.get("colour_objects"):
        foreground = foreground_mask(frame, empty_floor) if empty_floor is not None else None
        found = find_colour_objects(frame, camera, objects_cfg["colour_objects"], foreground, robot_xy(footprint, objects_cfg))
        objects += found

    if empty_floor is not None:
        mask = obstacle_mask(frame, empty_floor)
    else:
        mask = np.zeros(frame.shape[:2], np.uint8)
    origin, resolution = grid_cfg["origin"], grid_cfg["resolution"]
    grid = occupancy_from_mask(mask, camera.H, origin, resolution, grid_cfg["width"], grid_cfg["height"])
    # the obstacles as boxes in the map frame: without the robot (not in the empty-floor picture) and before
    # the colour cuboids are marked below (they are objects, not obstacles)
    robot_seen = None                   # the centre of the robot's blob in the picture (debugging)
    if footprint is not None:
        robot_seen = clear_robot_blob(grid, origin, resolution, footprint[0], footprint[1],
                                      float(objects_cfg.get("robot_clear_radius", 0.0)),
                                      search_radius=float(objects_cfg.get("robot_search_radius", 0.0)) or None)
    drop_specks(grid, resolution)
    obstacles = obstacle_boxes(grid, origin, resolution, objects=[(o["x"], o["y"]) for o in objects])
    # colour cuboids are too small for obstacle_mask, but the base must not drive over them: mark each one
    # (half its length around its centre); the path planner grows obstacles by the robot's radius
    for o in objects:
        if o["tag_id"] == -1:
            size = objects_cfg["colour_objects"][o["name"]]["size"]
            mark_disc(grid, origin, resolution, o["x"], o["y"], max(max(size) / 2, resolution), 100)
    if footprint is not None:
        clear_disc(grid, origin, resolution, footprint[0], footprint[1],
                   float(objects_cfg.get("robot_clear_radius", 0.0)))
    return {"objects": objects, "robot": robot, "grid": grid, "seen": sorted(seen), "obstacles": obstacles,
            "robot_seen": robot_seen}


def yaw_to_quaternion_zw(yaw):
    """(z, w) of the quaternion for a rotation of yaw about z."""
    return math.sin(yaw / 2), math.cos(yaw / 2)
