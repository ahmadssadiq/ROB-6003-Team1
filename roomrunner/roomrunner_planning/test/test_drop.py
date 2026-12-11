"""Drop (place) at home, next to a block, and plans that start with a block already in the gripper."""
from roomrunner_planning import pddl
from roomrunner_planning.validator import validate

OBJECTS = {"violet_cuboid": "block", "red_cuboid": "block", "yellow_cuboid": "block"}
PLACES = {"home"}


def test_pick_then_drop_at_home():
    goal = pddl.parse_goal("(:goal (and (on violet_cuboid home)))")
    steps = pddl.solve(goal, OBJECTS, PLACES)
    assert steps == [("go_to", "violet_cuboid"), ("pick", "violet_cuboid"), ("go_to", "home"), ("place", "home")]
    assert validate(steps, OBJECTS, PLACES) == []


def test_drop_next_to_a_block_then_go_home():
    goal = pddl.parse_goal("(:goal (and (on violet_cuboid red_cuboid) (robot-at home)))")
    steps = pddl.solve(goal, OBJECTS, PLACES)
    assert steps == [("go_to", "violet_cuboid"), ("pick", "violet_cuboid"), ("go_to", "red_cuboid"),
                     ("place", "red_cuboid"), ("go_to", "home")]
    assert validate(steps, OBJECTS, PLACES) == []


def test_a_plan_can_start_holding_a_block():
    goal = pddl.parse_goal("(:goal (on yellow_cuboid home))")
    steps = pddl.solve(goal, OBJECTS, PLACES, held="yellow_cuboid")
    assert steps == [("go_to", "home"), ("place", "home")]
    assert validate(steps, OBJECTS, PLACES, held="yellow_cuboid") == []


def test_picking_with_a_full_gripper_is_rejected():
    errors = validate([("go_to", "red_cuboid"), ("pick", "red_cuboid")], OBJECTS, PLACES, held="yellow_cuboid")
    assert errors and "already holding yellow_cuboid" in errors[0]


def test_dropping_with_an_empty_gripper_is_rejected():
    assert validate([("go_to", "home"), ("place", "home")], OBJECTS, PLACES)
