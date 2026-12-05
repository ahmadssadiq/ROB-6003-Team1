"""Shows live how far the leader arm is from the travel pose, so every episode starts from the same pose.

The travel pose is the home pose: the leader arm folded down onto its stops, pointing straight ahead, the wrist
turned so the wrist camera faces down at the floor.

    python travel_pose_check.py              # move the leader arm until every joint says OK, then Ctrl+C

The travel pose is manipulation.yaml travel_pose (pan, lift, elbow, wrist_flex, wrist_roll, in degrees): the arm
folded over the base while driving, the pose the arm is in when ACT takes over in a mission. The leader and the
robot arm use the same joint angles (degrees, LeRobot calibration), so the leader in this pose = the robot arm in it.

Run it before a recording session (not during one: lerobot-record holds the leader arm's port). Use it to learn
what the pose looks like, then bring the leader back to it by eye in each reset.
"""
import sys
import time

import yaml

from il_tools import ROOT, load_config

JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]
TOLERANCE_DEG = 12.0      # the leader resting on its stops reads within about 11 deg of the travel pose


def travel_pose():
    manipulation = ROOT / "roomrunner" / "roomrunner_bringup" / "config" / "manipulation.yaml"
    return yaml.safe_load(manipulation.read_text())["travel_pose"]


def main():
    from lerobot.teleoperators.so_leader import SO101LeaderConfig, SOLeader
    cfg = load_config()
    target = dict(zip(JOINTS, travel_pose()))
    leader = SOLeader(SO101LeaderConfig(port=cfg["leader"]["port"], id=cfg["leader"]["id"]))
    leader.connect(calibrate=False)
    print("Travel pose:", ", ".join(f"{j} {v:.0f}" for j, v in target.items()), "deg. Ctrl+C to stop.\n")
    try:
        while True:
            angles = leader.get_action()
            parts, ok = [], True
            for j in JOINTS:
                error = angles[f"{j}.pos"] - target[j]
                ok &= abs(error) <= TOLERANCE_DEG
                parts.append(f"{j.replace('shoulder_', '').replace('_flex', '')} {error:+5.0f}"
                             f"{' OK' if abs(error) <= TOLERANCE_DEG else '   '}")
            sys.stdout.write("\r" + " | ".join(parts) + ("   <- ALL OK" if ok else "             "))
            sys.stdout.flush()
            time.sleep(0.1)
    except KeyboardInterrupt:
        print()
    finally:
        leader.disconnect()


if __name__ == "__main__":
    main()
