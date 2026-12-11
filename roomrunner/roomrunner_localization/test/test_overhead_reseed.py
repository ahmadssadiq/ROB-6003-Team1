import math

from roomrunner_localization.overhead_reseed import needs_reseed


def test_close_poses_are_left_alone():
    assert not needs_reseed((1.0, 2.0, 0.5), (1.03, 2.02, 0.55), 0.06, 0.10)


def test_a_far_or_turned_pose_is_reseeded():
    assert needs_reseed((2.52, -0.90, 1.4), (2.28, -0.93, 1.4), 0.06, 0.10)       # 24 cm off (the 12-10 run)
    assert needs_reseed((1.0, 2.0, 0.0), (1.0, 2.0, math.radians(10)), 0.06, 0.10)
    assert needs_reseed((1.0, 2.0, math.pi - 0.01), (1.0, 2.0, -math.pi + 0.3), 0.06, 0.10)


def test_angles_wrap():
    assert not needs_reseed((1.0, 2.0, math.pi - 0.02), (1.0, 2.0, -math.pi + 0.02), 0.06, 0.10)


def test_no_ekf_pose_yet_is_reseeded():
    assert needs_reseed(None, (0.0, 0.0, 0.0), 0.06, 0.10)
