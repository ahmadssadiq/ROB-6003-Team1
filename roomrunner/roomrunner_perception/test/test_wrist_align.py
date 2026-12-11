import math

import numpy as np

from roomrunner_perception.wrist_align import correction, find_blob, fit_homography, to_base


def test_find_blob_red_wraps_around_hue_zero():
    image = np.full((480, 640, 3), 120, np.uint8)
    image[300:340, 500:540] = (30, 30, 220)                       # a red square (BGR)
    u, v, area = find_blob(image, [168, 100, 90], [4, 255, 255])
    assert abs(u - 519.5) < 1 and abs(v - 319.5) < 1 and area > 1400
    assert find_blob(image, [18, 90, 120], [35, 255, 255]) is None


def test_homography_fit_recovers_known_points():
    H_true = np.array([[0.0, -0.0004, 0.35], [-0.0005, 0.0, 0.16], [0.0, 0.001, 1.0]])
    pixels = [(100, 400), (540, 400), (120, 150), (520, 150), (320, 260), (200, 330)]
    points = []
    for u, v in pixels:
        p = H_true @ [u, v, 1.0]
        points.append((p[0] / p[2], p[1] / p[2]))
    H, error = fit_homography(pixels, points)
    assert error < 1e-6
    assert math.dist(to_base(H, 300, 300), to_base(H_true, 300, 300)) < 1e-6


def test_correction_puts_the_object_at_the_standoff():
    ax, ay = 0.18, -0.125                                        # the 12-10 red try: right of the gripper
    forward, left, turn = correction((ax, ay), 0.24)
    dx, dy = ax - forward, ay - left                              # the object after the move, old axes
    c, s = math.cos(-turn), math.sin(-turn)
    assert math.isclose(c * dx - s * dy, 0.24, abs_tol=1e-9) and abs(s * dx + c * dy) < 1e-9


K = [[337.9, 0.0, 344.1], [0.0, 337.5, 264.1], [0.0, 0.0, 1.0]]     # the robot's front camera
DIST = [0.0318, -0.0693, 0.0032, 0.0018, 0.0180]


def test_cube_distance_from_its_bottom_edge():
    from roomrunner_perception.wrist_align import cube_ahead
    # the 12-10 red try, cube centred: blob (296, 370, 70 x 84) -> about 0.27 m ahead of the base centre
    x, y, too_close = cube_ahead((296, 370, 70, 84), 480, K, DIST, 0.132, 0.043, 0.1676)
    assert 0.25 < x < 0.29 and abs(y) < 0.03 and not too_close
    # bottom edge cut by the picture: too close to measure
    assert cube_ahead((238, 382, 124, 98), 480, K, DIST, 0.132, 0.043, 0.1676)[2]


def test_further_cubes_are_higher_in_the_picture():
    from roomrunner_perception.wrist_align import cube_ahead
    near = cube_ahead((300, 380, 60, 80), 480, K, DIST, 0.132, 0.043, 0.1676)[0]
    far = cube_ahead((300, 340, 40, 50), 480, K, DIST, 0.132, 0.043, 0.1676)[0]
    assert far > near
