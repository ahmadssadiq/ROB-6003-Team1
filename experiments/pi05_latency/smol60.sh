#!/usr/bin/env bash
set -euo pipefail
export PATH="/opt/slurm/bin:$PATH"
export SMOL_CODE="$(cd "$(dirname "$0")" && pwd)"
cd "/scratch/$USER/roomrunner_latency"
export HF_HOME="$PWD/cache/hf" HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4
export PI05_RUN=runs/pi05-26803835
export SOURCE=runs/smol-26842985/step-020000
for f in "$SOURCE"/{config.json,model.safetensors} "$SMOL_CODE"/{filter_actions,smol_train,smol_validation,roomrunner_data}.py training_limits.npy;do test -s "$f";done
if [[ ${1:-} == check ]];then
 exec smol-env/bin/python "$SMOL_CODE/smol_train.py" --steps 60000 --continue-20k "$SOURCE" --check
fi
[[ ${1:-} == submit ]] || exit 2
exec 9>.vla-submit.lock
flock -n 9
jobs=$(squeue -h -u "$USER")
if [[ -n "$jobs" ]]; then echo "Queue occupied: $jobs";exit 1;fi
echo QUEUE_CLEAR
sbatch --account=torch_pr_1478_tandon_priority --gres=gpu:1 --constraint=h100 --cpus-per-task=8 --mem=96G --time=06:00:00 --job-name=smol-60k -o smol-%j.log --wrap='exec smol-env/bin/python -u "$SMOL_CODE/smol_train.py" --steps 60000 --continue-20k "$SOURCE" --out runs/smol-$SLURM_JOB_ID'
