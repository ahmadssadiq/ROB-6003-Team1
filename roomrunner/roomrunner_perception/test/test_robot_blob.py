import numpy as np

from roomrunner_perception.overhead_pipeline import clear_robot_blob

ORIGIN, RES = (0.0, 0.0), 0.05


def grid_with(*boxes):
    """A 60 x 60 cell (3 x 3 m) grid with occupied boxes (x0, y0, x1, y1 in m)."""
    grid = np.zeros((60, 60), np.int8)
    for x0, y0, x1, y1 in boxes:
        grid[int(y0 / RES):int(y1 / RES), int(x0 / RES):int(x1 / RES)] = 100
    return grid


def test_the_robot_body_is_cleared_even_when_the_pose_is_off():
    grid = grid_with((1.0, 1.0, 1.35, 1.3))                      # the robot body, centre (1.175, 1.15)
    seen = clear_robot_blob(grid, ORIGIN, RES, 1.45, 1.15, 0.30)  # the pose 27 cm off
    assert not (grid == 100).any()
    assert abs(seen[0] - 1.175) < 0.03 and abs(seen[1] - 1.15) < 0.03


def test_a_wall_next_to_the_robot_stays():
    grid = grid_with((1.0, 1.0, 1.35, 1.3), (1.6, 0.0, 1.7, 3.0))  # robot and a 3 m wall 30 cm away
    clear_robot_blob(grid, ORIGIN, RES, 1.175, 1.15, 0.30)
    assert (grid[:, 32:34] == 100).all()
    assert not (grid[20:26, 20:27] == 100).any()


def test_an_obstacle_out_of_reach_stays_and_nothing_seen_gives_none():
    grid = grid_with((2.4, 2.4, 2.7, 2.7))
    before = (grid == 100).sum()
    assert clear_robot_blob(grid, ORIGIN, RES, 1.0, 1.0, 0.30) is None
    assert (grid == 100).sum() == before > 0


def test_the_robot_is_found_60_cm_from_a_wrong_pose_but_a_thin_box_is_not():
    # 12-10: the robot's body at (2.05, 0.6) [shifted frame], its pose said 0.6 m away; a thin 0.25 x 0.6 box nearer
    grid = grid_with((1.85, 0.4, 2.3, 0.85), (1.1, 0.9, 1.35, 1.5))
    seen = clear_robot_blob(grid, ORIGIN, RES, 1.45, 0.6, 0.30, max_size=0.75, search_radius=0.9)
    assert abs(seen[0] - 2.075) < 0.04 and abs(seen[1] - 0.625) < 0.04
    assert (grid[18:30, 22:27] == 100).all()                   # the thin box stays an obstacle


def test_cables_cut_by_the_picture_edge_are_not_the_robot():
    # 12-10: the pose (from a far marker) was nearer the cables at the grid's edge than the body
    grid = grid_with((1.0, 1.0, 1.4, 1.4), (1.6, 0.0, 1.7, 0.45))    # body 0.4 x 0.4; cables at the bottom edge
    seen = clear_robot_blob(grid, ORIGIN, RES, 1.55, 0.35, 0.30, max_size=0.75, search_radius=0.9)
    assert abs(seen[0] - 1.2) < 0.04 and abs(seen[1] - 1.2) < 0.04


def test_specks_are_dropped_but_obstacles_stay():
    from roomrunner_perception.overhead_pipeline import drop_specks
    grid = grid_with((1.0, 1.0, 1.3, 1.3))                      # a 30 x 30 cm obstacle
    grid[5, 5] = grid[40, 50] = 100                              # two 5 cm specks
    grid[20:22, 10:12] = 100                                     # a 10 x 10 cm speck
    assert drop_specks(grid, RES) == 6
    assert (grid == 100).sum() == 36 and (grid[20:26, 20:26] == 100).all()


def test_a_body_cut_by_the_edge_is_cleared_but_not_reported():
    grid = grid_with((0.0, 1.0, 0.3, 1.3))                      # the robot half out of the picture (left edge)
    assert clear_robot_blob(grid, ORIGIN, RES, 0.15, 1.15, 0.30, max_size=0.75, search_radius=0.9) is None
    assert not (grid == 100).any()
