"""Path check (experimental): a new obstacle on the path ahead means plan again."""
import numpy as np

from roomrunner_planning.path_check import path_blocked

ORIGIN, RES = (-3.0, -2.5), 0.05
PATH = [(x / 10, 0.0) for x in range(0, 21)]             # 0 to 2 m east along y = 0


def room(obstacle=None):
    grid = np.full((100, 120), -1, np.int8)              # all unknown
    if obstacle:
        x, y = obstacle
        grid[int((y - ORIGIN[1]) / RES), int((x - ORIGIN[0]) / RES)] = 100
    return grid


def test_a_free_or_unknown_path_is_not_blocked():
    assert not path_blocked(room(), ORIGIN, RES, PATH, (0.0, 0.0))


def test_an_obstacle_on_the_path_ahead_blocks_it():
    assert path_blocked(room((1.0, 0.05)), ORIGIN, RES, PATH, (0.0, 0.0))


def test_obstacles_beside_behind_or_far_ahead_do_not():
    assert not path_blocked(room((1.0, 0.4)), ORIGIN, RES, PATH, (0.0, 0.0))     # 0.4 m beside the path
    assert not path_blocked(room((0.3, 0.0)), ORIGIN, RES, PATH, (1.0, 0.0))     # already passed
    assert not path_blocked(room((1.9, 0.0)), ORIGIN, RES, PATH, (0.0, 0.0))     # beyond the 1.5 m horizon
