"""Floor detection (experimental): rays end where an obstacle touches the floor, in the map frame."""
import math

import cv2
import numpy as np
import pytest

from roomrunner_perception.floor_detection import (column_floor_mask, floor_mask, floor_rays, front_camera,
                                                   reference_colour)

K = np.array([[342.8, 0.0, 320.0], [0.0, 342.8, 240.0], [0.0, 0.0, 1.0]])   # the simulator's front camera
FLOOR, BOX = (90, 90, 88), (115, 102, 90)                                  # sim colours (0.35 grey, 0.45 brown)


def level_camera(x=0.0, y=0.0, yaw=0.0, height=0.065):
    """T_map_camera of a level front camera at (x, y, height) looking along yaw (OpenCV axes)."""
    c, s = math.cos(yaw), math.sin(yaw)
    T = np.eye(4)
    T[:3, :3] = np.column_stack([(s, -c, 0.0), (0.0, 0.0, -1.0), (c, s, 0.0)])    # x right, y down, z forward
    T[:3, 3] = (x, y, height)
    return T


def scene(camera, box_x=0.8, half_width=0.3, height=0.12):
    """A floor picture with the front face of a box standing at x = box_x, y in [-half_width, half_width]."""
    image = np.empty((480, 640, 3), np.uint8)
    image[:] = FLOOR
    image[:240] = (200, 200, 200)                                           # above the horizon: the room
    corners = [camera.to_pixel((box_x, sy * half_width), z) for sy, z in ((-1, 0), (1, 0), (1, height), (-1, height))]
    cv2.fillPoly(image, [np.round(corners).astype(np.int32)], BOX)
    return image


def test_rays_stop_at_the_box_and_run_free_elsewhere():
    camera = front_camera(K, level_camera())
    image = scene(camera)
    rays = floor_rays(floor_mask(image, reference_colour(image)), camera, max_range=1.2)
    hits = [end for end, hit in rays if hit]
    free = [end for end, hit in rays if not hit]
    assert hits and free
    for x, y in hits:                                       # every hit is on the box's face
        assert x == pytest.approx(0.8, abs=0.05) and abs(y) <= 0.3 + 0.05
    for x, y in free:                                       # free rays reach the range cap, beside the box
        assert math.hypot(x, y) == pytest.approx(1.2, abs=0.02) and (abs(y) > 0.25 or x > 0.85)


def test_the_box_is_found_from_another_pose():
    """The same box seen from a robot standing elsewhere and turned: still at x = 0.8 in the map frame."""
    T = level_camera(x=0.2, y=0.15, yaw=math.radians(-10))
    camera = front_camera(K, T)
    image = scene(camera)
    hits = [end for end, hit in floor_rays(floor_mask(image, reference_colour(image)), camera, 1.2) if hit]
    assert hits and all(x == pytest.approx(0.8, abs=0.05) for x, _ in hits)


def test_a_far_box_beyond_the_range_is_not_reported():
    camera = front_camera(K, level_camera())
    image = scene(camera, box_x=2.0)
    rays = floor_rays(floor_mask(image, reference_colour(image)), camera, max_range=1.2)
    assert not any(hit for _, hit in rays)


def test_the_column_mask_finds_the_box_and_ignores_a_light_gradient():
    """Far floor lighter than near floor (as the simulator's lighting): the single-patch mask calls it an
    obstacle, the column walk does not, and both still stop at the box."""
    camera = front_camera(K, level_camera())
    image = scene(camera).astype(float)
    image[240:] += np.linspace(25, 0, 240)[:, None, None]                  # brighter towards the horizon
    image = np.clip(image, 0, 255).astype(np.uint8)
    old = [end for end, hit in floor_rays(floor_mask(image, reference_colour(image)), camera, 1.2) if hit]
    new = [end for end, hit in floor_rays(column_floor_mask(image), camera, 1.2) if hit]
    assert any(x < 0.6 for x, _ in old)                                     # false hits short of the box
    assert new and all(x == pytest.approx(0.8, abs=0.06) and abs(y) <= 0.35 for x, y in new)
