"""Check a trained ACT model on recorded episodes, without the robot: how far its commands are from yours.

    python offline_check.py ~/roomrunner_data/act_pick/checkpoints/last/pretrained_model
    python offline_check.py <pretrained_model> --dataset <dataset root> --episodes 3 40 120

For every chosen episode the model gets the recorded camera frames and arm state, step by step, and its
command is compared with the demonstration's. A model that learned the task is a few degrees off on these
(the 50k model: 2 to 7 deg); 15 deg or more means it barely uses the cameras (the 200k model trained with
pretrained_backbone_weights=null: 16 to 33 deg). Run it before any test on the robot.
"""
import argparse
import glob
import sys
from pathlib import Path

import numpy as np

NAMES = ["pan", "lift", "elbow", "wrist_flex", "wrist_roll", "gripper"]


def episode_frames(root, row, cam):
    import av
    k = f"videos/observation.images.{cam}"
    path = (f"{root}/videos/observation.images.{cam}/chunk-{int(row[k + '/chunk_index']):03d}/"
            f"file-{int(row[k + '/file_index']):03d}.mp4")
    start, frames = round(row[k + "/from_timestamp"] * 30), []
    for i, frame in enumerate(av.open(path).decode(video=0)):
        if i >= start + row.length:
            break
        if i >= start:
            frames.append(frame.to_ndarray(format="rgb24"))
    return frames


def main():
    import pandas as pd
    import pyarrow.parquet as pq
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from roomrunner_manipulation.act_policy import ActPolicy
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("model")
    parser.add_argument("--dataset", default=str(Path.home() / "roomrunner_data" / "clean187" / "roomrunner_pick"))
    parser.add_argument("--episodes", type=int, nargs="+", default=[20, 120, 170])
    args = parser.parse_args()
    root = Path(args.dataset).expanduser()
    episodes = pd.concat([pq.read_table(f).to_pandas() for f in sorted(glob.glob(f"{root}/meta/episodes/*/*.parquet"))])
    data = pd.concat([pq.read_table(f).to_pandas() for f in sorted(glob.glob(f"{root}/data/*/*.parquet"))])
    policy = ActPolicy(args.model)
    worst = 0.0
    for e in args.episodes:
        row = episodes[episodes.episode_index == e].iloc[0]
        steps = data[data.episode_index == e]
        front, wrist = episode_frames(root, row, "front"), episode_frames(root, row, "wrist")
        policy.reset()
        predicted = [policy.step({"front": front[k], "wrist": wrist[k]}, steps["observation.state"].iloc[k])
                     for k in range(len(steps))]
        error = np.abs(np.array(predicted) - np.stack(steps["action"].values)).mean(0)
        worst = max(worst, float(error[:5].max()))
        print(f"episode {e} ({row['tasks'][0]}): " + ", ".join(f"{n} {v:.1f}" for n, v in zip(NAMES, error)))
    print(f"worst joint error {worst:.1f} deg: " + ("looks learned" if worst < 10 else
                                                    "too far off: the model barely uses the cameras"))


if __name__ == "__main__":
    main()
