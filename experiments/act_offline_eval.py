"""Offline check of the ACT pick policy against the recorded demonstrations (open loop, no robot).

For a sample of episodes, the policy sees the recorded front + wrist images and arm state at a frame and
predicts its 100-step action chunk; the chunk is compared with the actions the operator actually recorded
next. Also times each prediction on this PC. The policy was trained on all 279 episodes, so this measures
how well it reproduces the demonstrations, not how it does on unseen scenes.

    conda run -n ros_mujoco python experiments/act_offline_eval.py \
        --policy ~/roomrunner_data/act_pick_download_235k_bs8/unpacked/360000/pretrained_model \
        --dataset ~/roomrunner_data/clean279/roomrunner_pick --per-colour 10 --every 30

Writes act_eval.npz (chunk errors, example episode, latency) to --out.
"""
import argparse
import time
from pathlib import Path

import numpy as np
import torch
from lerobot.configs.policies import PreTrainedConfig
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies import get_policy_class, make_pre_post_processors

TASK_COLOURS = ("violet", "red", "yellow")


def load_policy(path):
    config = PreTrainedConfig.from_pretrained(path)
    config.pretrained_path = path
    policy = get_policy_class(config.type).from_pretrained(path).eval()
    pre, post = make_pre_post_processors(config, pretrained_path=path,
                                         preprocessor_overrides={"device_processor": {"device": "cpu"}})
    return policy, pre, post


def predict_chunk(policy, pre, post, item, task):
    """Predicted actions (chunk x 6) for one dataset frame, and the seconds it took."""
    observation = {k: v for k, v in item.items() if k.startswith("observation.")}
    observation["task"] = task
    start = time.perf_counter()
    with torch.inference_mode():
        batch = pre(observation)
        chunk = policy.predict_action_chunk(batch)              # 1 x chunk x 6, normalized
        actions = post(chunk)
    return np.asarray(actions.cpu()).reshape(-1, 6), time.perf_counter() - start


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--policy", required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--per-colour", type=int, default=10, help="episodes sampled per cube colour")
    parser.add_argument("--every", type=int, default=30, help="query a chunk every N frames")
    parser.add_argument("--out", default="~/roomrunner_data/presentation/act_eval")
    args = parser.parse_args()
    torch.set_num_threads(2)
    root = Path(args.dataset).expanduser()
    out = Path(args.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)

    data = LeRobotDataset(root.name, root=root)
    tasks = data.meta.tasks                                     # task text -> index (pandas)
    task_of = {int(row.task_index): text for text, row in tasks.iterrows()}
    episodes = data.meta.episodes
    starts = np.asarray(episodes["dataset_from_index"])
    ends = np.asarray(episodes["dataset_to_index"])
    colour_of = []
    for ep in range(len(starts)):
        text = task_of[int(data.hf_dataset[int(starts[ep])]["task_index"])].lower()
        colour_of.append(next((c for c in TASK_COLOURS if c in text), "other"))
    rng = np.random.default_rng(0)
    picked = []
    for colour in TASK_COLOURS:
        eps = [e for e, c in enumerate(colour_of) if c == colour]
        picked += sorted(rng.choice(eps, size=min(args.per_colour, len(eps)), replace=False).tolist())
    print(f"{len(starts)} episodes ({', '.join(f'{c} {colour_of.count(c)}' for c in TASK_COLOURS)}); "
          f"evaluating {len(picked)}")

    policy, pre, post = load_policy(str(Path(args.policy).expanduser()))
    chunk_size = policy.config.chunk_size
    errors, err_colour, latency = [], [], []                    # errors: queries x chunk x 6 (nan past episode end)
    all_actions = np.asarray(data.hf_dataset.with_format("numpy")["action"])
    for n, ep in enumerate(picked):
        a, b = int(starts[ep]), int(ends[ep])
        for f in range(a, b - 10, args.every):
            item = data[f]
            pred, dt = predict_chunk(policy, pre, post, item, task_of[int(item["task_index"])])
            truth = all_actions[f:min(f + chunk_size, b)]
            e = np.full((chunk_size, 6), np.nan)
            e[:len(truth)] = np.abs(pred[:len(truth)] - truth)
            errors.append(e)
            err_colour.append(colour_of[ep])
            latency.append(dt)
        print(f"  episode {ep} ({colour_of[ep]}) done [{n + 1}/{len(picked)}], "
              f"median prediction {np.median(latency):.2f} s", flush=True)

    # One episode played as on the robot: predict, play all 100 actions, predict again.
    ep = picked[0]
    a, b = int(starts[ep]), int(ends[ep])
    played = []
    for f in range(a, b, chunk_size):
        item = data[f]
        pred, _ = predict_chunk(policy, pre, post, item, task_of[int(item["task_index"])])
        played.append(pred[:min(chunk_size, b - f)])
    np.savez(out / "act_eval.npz", errors=np.asarray(errors), colours=np.asarray(err_colour),
             latency=np.asarray(latency), example_pred=np.concatenate(played), example_true=all_actions[a:b],
             example_episode=ep, example_colour=colour_of[ep], fps=data.meta.fps,
             episode_lengths=(ends - starts), episode_colours=np.asarray(colour_of),
             joint_names=np.asarray(data.meta.features["action"]["names"]))
    print(f"wrote {out / 'act_eval.npz'}")


if __name__ == "__main__":
    main()
