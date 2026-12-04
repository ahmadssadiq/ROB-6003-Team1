"""Keeps an object the overhead camera stops seeing while the robot stands next to it.

Parked next to an object (0.24 m away, robot.yaml reach.standoff), the robot can hide it from the overhead
camera: in the simulator its stretched-out arm covers the tray's tag. /objects then no longer lists it, and
the next request fails ("'tray' is not in the room"). An object that disappears while the robot is within
keep_radius of where it was last seen is most likely hidden by the robot, so it is kept at that position;
once the robot is farther away and the object is still not seen, it really moved (or the robot holds it)
and it is dropped.

    known = remember(known, {o.name: o for o in msg.objects}, robot_xy, position_of)
"""
import math

KEEP_RADIUS = 0.6   # m: the base (0.15 m) and the stretched-out arm (0.41 m from the centre), plus a little


def remember(known, seen, robot_xy, position_of, keep_radius=KEEP_RADIUS):
    """The objects to plan with: everything seen now, plus each object of known that is not seen now but was
    last within keep_radius of the robot. known, seen: {name: object}; robot_xy: (x, y) in the map frame, or
    None (no pose: nothing is kept); position_of(object) -> (x, y) in the map frame."""
    merged = dict(seen)
    if robot_xy is None:
        return merged
    for name, obj in known.items():
        if name in seen:
            continue
        x, y = position_of(obj)
        if math.hypot(x - robot_xy[0], y - robot_xy[1]) <= keep_radius:
            merged[name] = obj
    return merged
