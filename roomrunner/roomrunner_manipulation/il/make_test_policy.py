"""An untrained ACT policy in the format of a real checkpoint, to try pick_place_server mode "act" (and the
simulator) before there is any data. Its actions mean nothing; only the plumbing is tested.

    python make_test_dataset.py                       # first: the made-up dataset (its features and stats)
    python make_test_policy.py                        # -> ~/roomrunner_data/test_act_policy
Run with the conda Python (LeRobot). No download: the image backbone starts without pretrained weights.
"""
import argparse
from pathlib import Path

from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies import make_pre_post_processors
from lerobot.policies.act.configuration_act import ACTConfig
from lerobot.policies.act.modeling_act import ACTPolicy
from lerobot.utils.feature_utils import dataset_to_policy_features


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", default="~/roomrunner_data/test_pick")
    parser.add_argument("--out", default="~/roomrunner_data/test_act_policy")
    args = parser.parse_args()
    dataset = LeRobotDataset("team1/test_pick", root=Path(args.dataset).expanduser())
    features = dataset_to_policy_features(dataset.meta.features)
    config = ACTConfig(input_features={k: v for k, v in features.items() if k.startswith("observation.")},
                       output_features={"action": features["action"]}, pretrained_backbone_weights=None,
                       device="cpu", push_to_hub=False)
    policy = ACTPolicy(config)
    pre, post = make_pre_post_processors(config, dataset_stats=dataset.meta.stats)
    out = Path(args.out).expanduser()
    policy.save_pretrained(out)
    pre.save_pretrained(out)
    post.save_pretrained(out)
    print(f"wrote {out}: cameras {[k for k in config.input_features if 'images' in k]}")


if __name__ == "__main__":
    main()
