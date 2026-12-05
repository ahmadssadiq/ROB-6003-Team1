"""Moves the robot arm slowly into the travel pose, so an ACT test starts where every episode started.

    python go_to_travel_pose.py              # about 4 s; the arm keeps holding the pose afterwards

The travel pose is manipulation.yaml travel_pose (degrees, gripper closed). lerobot-rollout returns the arm to
the position it found at the start after each try, so running this first makes every try start from it.
"""
import time

import numpy as np

from il_tools import load_config
from travel_pose_check import JOINTS, travel_pose

SECONDS, STEPS = 4.0, 80


def main():
    from lerobot.robots.so_follower import SO101FollowerConfig, SOFollower
    cfg = load_config()
    robot = SOFollower(SO101FollowerConfig(port=cfg["robot"]["port"], id=cfg["robot"]["id"],
                                       disable_torque_on_disconnect=False))   # keeps holding the pose
    robot.connect(calibrate=False)
    try:
        start = robot.get_observation()
        names = [f"{j}.pos" for j in JOINTS] + ["gripper.pos"]
        a = np.array([start[n] for n in names])
        b = np.array(list(travel_pose()) + [start["gripper.pos"]])     # the gripper stays as it is
        print("from", np.round(a).astype(int).tolist(), "to", np.round(b).astype(int).tolist())
        for k in range(1, STEPS + 1):
            robot.send_action(dict(zip(names, a + (b - a) * k / STEPS)))
            time.sleep(SECONDS / STEPS)
        time.sleep(0.5)
        end = robot.get_observation()
        print("now ", [round(end[n]) for n in names])
    finally:
        robot.disconnect()


if __name__ == "__main__":
    main()
