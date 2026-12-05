"""Continue training an ACT model on a (bigger) dataset: the training command, checked before it runs.

    python finetune_act.py                       # print the command (base: the 50k model, data: 187 episodes)
    python finetune_act.py --run                 # run it here (needs an NVIDIA GPU; the mini PC has none)
    python finetune_act.py --base <pretrained_model> --dataset <dataset root> --steps 100000 --device cuda

Starting from a trained model (--policy.path) keeps all its weights, including the image backbone that
learned to see the cube; LeRobot takes the normalization statistics from the new dataset. Never add
--policy.pretrained_backbone_weights=null when training from scratch: the image backbone then starts from
random weights and, with a few hundred demonstrations, the policy barely uses the cameras (the 200k model of
Dec 4: 16 to 33 deg off on its own training episodes, it never grasped).
Check a new checkpoint before the robot: python offline_check.py <checkpoint>/pretrained_model
"""
import argparse
import json
import shlex
import subprocess
import sys
from pathlib import Path

HOME = Path.home() / "roomrunner_data"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base", default=str(HOME / "act_pick_50k_original" / "pretrained_model"))
    parser.add_argument("--dataset", default=str(HOME / "clean187" / "roomrunner_pick"))
    parser.add_argument("--out", default=str(HOME / "act_pick_finetune"))
    parser.add_argument("--steps", type=int, default=100000)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--save-freq", type=int, default=10000)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--run", action="store_true")
    args = parser.parse_args()

    base, dataset = Path(args.base).expanduser(), Path(args.dataset).expanduser()
    problems = []
    if not (base / "model.safetensors").exists():
        problems.append(f"no model.safetensors in {base}")
    if not (dataset / "meta" / "info.json").exists():
        problems.append(f"no LeRobot dataset at {dataset}")
    if problems and args.run:
        sys.exit("Fix first:\n  " + "\n  ".join(problems))
    if (dataset / "meta" / "info.json").exists():
        info = json.loads((dataset / "meta" / "info.json").read_text())
        print(f"dataset: {info['total_episodes']} episodes, {info['total_frames']} frames")
    command = ["lerobot-train", f"--policy.path={base}", "--dataset.repo_id=team1/roomrunner_pick",
               f"--dataset.root={dataset}", f"--output_dir={Path(args.out).expanduser()}", "--job_name=act_finetune",
               f"--steps={args.steps}", f"--batch_size={args.batch}", f"--save_freq={args.save_freq}",
               "--log_freq=200", "--num_workers=2", f"--policy.device={args.device}",
               "--policy.push_to_hub=false", "--wandb.enable=false"]
    print(" ".join(shlex.quote(c) for c in command))
    if args.run:
        subprocess.run(command, check=False)


if __name__ == "__main__":
    main()
