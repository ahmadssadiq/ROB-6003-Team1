"""An object hidden by the robot next to it stays known; one that disappears elsewhere is dropped."""
from roomrunner_planning.object_memory import remember

TRAY, CUBE = ("tray", 1.5, 0.9), ("violet_cuboid", -1.3, 0.1)


def objects(*items):
    return {name: (x, y) for name, x, y in items}


def position(obj):
    return obj


def test_everything_seen_is_kept():
    assert remember({}, objects(TRAY, CUBE), (0.0, 0.0), position) == objects(TRAY, CUBE)


def test_an_object_hidden_by_the_robot_next_to_it_stays():
    known = objects(TRAY, CUBE)
    robot = (1.5 - 0.24, 0.9)                    # parked 0.24 m from the tray (reach.standoff)
    assert remember(known, objects(CUBE), robot, position) == objects(TRAY, CUBE)


def test_an_object_gone_while_the_robot_is_far_away_is_dropped():
    known = objects(TRAY, CUBE)
    assert remember(known, objects(TRAY), (1.0, -1.0), position) == objects(TRAY)


def test_nothing_is_kept_without_a_robot_pose():
    assert remember(objects(TRAY, CUBE), objects(CUBE), None, position) == objects(CUBE)


def test_a_new_position_replaces_the_remembered_one():
    known = objects(TRAY)
    assert remember(known, objects(("tray", 1.0, 1.0)), (1.3, 0.9), position) == objects(("tray", 1.0, 1.0))
