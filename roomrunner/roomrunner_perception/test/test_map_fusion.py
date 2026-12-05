"""The room map (experimental): overhead where it sees, the robot's floor rays elsewhere."""
import numpy as np

from roomrunner_perception.map_fusion import RoomMap, line_cells

BOUNDS = (-3.0, -2.5, 3.0, 2.5)                 # the simulator room


def overhead_grid():
    """The simulator's overhead grid: 4 x 3 m from (-2, -1.5), 5 cm, one obstacle cell block."""
    grid = np.zeros((60, 80), np.int8)
    grid[20:24, 30:34] = 100                     # x -0.5 to -0.3, y -0.5 to -0.3
    return grid


def test_the_overhead_grid_lands_in_the_right_room_cells():
    room = RoomMap(BOUNDS)
    room.set_overhead(overhead_grid(), (-2.0, -1.5), 0.05)
    fused = room.fused()
    assert fused.shape == (100, 120)
    assert fused[room.cell(-0.4, -0.4)] == 100 and fused[room.cell(0.5, 0.5)] == 0
    assert fused[room.cell(2.5, 2.0)] == -1      # outside the overhead view, nothing seen yet


def test_floor_rays_fill_the_part_the_overhead_camera_does_not_see():
    room = RoomMap(BOUNDS)
    room.set_overhead(overhead_grid(), (-2.0, -1.5), 0.05)
    for _ in range(3):                           # the same view in three frames
        room.add_ray((2.1, 2.0), (2.7, 2.0), hit=True)
    fused = room.fused()
    assert fused[room.cell(2.7, 2.0)] == 100    # the obstacle at the ray's end
    assert fused[room.cell(2.4, 2.0)] == 0       # free floor before it
    assert fused[room.cell(2.4, 1.8)] == -1      # beside the ray: still unknown


def test_the_overhead_camera_wins_where_it_sees():
    room = RoomMap(BOUNDS)
    room.set_overhead(overhead_grid(), (-2.0, -1.5), 0.05)
    for _ in range(5):
        room.add_ray((0.0, 0.0), (0.5, 0.0), hit=True)         # a wrong ego obstacle at (0.5, 0)
    assert room.ego()[room.cell(0.5, 0.0)] == 100
    assert room.fused()[room.cell(0.5, 0.0)] == 0             # the overhead says free there


def test_a_cell_seen_wrongly_can_change_back():
    room = RoomMap(BOUNDS)
    for _ in range(10):
        room.add_ray((2.1, 2.0), (2.7, 2.0), hit=True)
    for _ in range(7):
        room.add_ray((2.1, 2.0), (2.9, 2.0), hit=False)        # the obstacle is gone
    assert room.ego()[room.cell(2.7, 2.0)] != 100               # no longer an obstacle
    for _ in range(5):
        room.add_ray((2.1, 2.0), (2.9, 2.0), hit=False)
    assert room.ego()[room.cell(2.7, 2.0)] == 0                 # free again (the clamp makes this possible)


def test_line_cells_and_save(tmp_path):
    assert line_cells((0, 0), (3, 0)) == [(0, 0), (1, 0), (2, 0), (3, 0)]
    assert line_cells((0, 0), (2, 2)) == [(0, 0), (1, 1), (2, 2)]
    room = RoomMap(BOUNDS)
    room.set_overhead(overhead_grid(), (-2.0, -1.5), 0.05)
    stem = str(tmp_path / "room")
    room.save(stem)
    header = open(stem + ".pgm", "rb").read(20)
    assert header.startswith(b"P5\n120 100\n255\n")
    assert np.load(stem + ".npz")["fused"].shape == (100, 120)
