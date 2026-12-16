#!/bin/bash
#SBATCH --account=torch_pr_1478_tandon_priority
#SBATCH --job-name=pi05-stack
#SBATCH --gres=gpu:1
#SBATCH --constraint=h100
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=24:00:00
#SBATCH --output=pi05-%j.log
set -eu
cd "/scratch/$USER/roomrunner_latency"
export HF_HOME="$PWD/cache/hf" HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4
exec env/bin/python -u train.py --out "runs/pi05-$SLURM_JOB_ID" "$@"
