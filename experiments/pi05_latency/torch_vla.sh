#!/usr/bin/env bash
set -euo pipefail
export PATH="/opt/slurm/bin:$PATH"
cd "/scratch/$USER/roomrunner_latency"
export HF_HOME="$PWD/cache/hf" OMP_NUM_THREADS=4
export PI05_RUN=runs/pi05-26803835
export PYTHONPATH="$PWD/vla"
account=torch_pr_1478_tandon_priority
need() { for f in "$@"; do test -s "$f" || { echo "Missing $f" >&2; exit 1; }; done; }
need "$PI05_RUN/splits.json" vla/roomrunner_data.py
case "$1" in
  stage)
    need env/bin/python
    env/bin/python -m venv smol-env
    env/bin/uv pip install --python smol-env/bin/python --cache-dir cache/uv 'lerobot[smolvla]==0.7.1' av duckdb
    smol-env/bin/python -c 'from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy'
    smol-env/bin/hf download lerobot/smolvla_base config.json model.safetensors --local-dir smol-base
    smol-env/bin/hf download HuggingFaceTB/SmolVLM2-500M-Video-Instruct --include "*.json" --include "*.txt" --include "*.jinja"
    exit ;;
  serve|session|check)
    need env/bin/python weights/model.safetensors weights/config.json tokenizer.model training_limits.npy vla/server.py vla/filter_actions.py "$PI05_RUN/stats.json" "$PI05_RUN"/step-035000/adapter_{model.safetensors,config.json}
    need vla/{live.sh,models.py,smol_server.py} smol-env/bin/python runs/smol-{26842985,26935886}/stats.json
    need runs/smol-26842985/step-020000/{config.json,model.safetensors} runs/smol-26935886/step-0{55,60}000/{config.json,model.safetensors}
    export PI05_DEPLOY=35k PI05_ENSEMBLE=1 ;;
  smoke|train)
    need smol-env/bin/python smol-base/{config.json,model.safetensors} vla/smol_train.py roomrunner_stack/meta/info.json ;;
  *) echo "Use check, session, serve, stage, smoke or train" >&2; exit 2 ;;
esac
export HF_HUB_OFFLINE=1
exec 9>.vla-submit.lock
flock -n 9 || { echo "Another VLA launch in progress" >&2; exit 1; }
jobs=$(squeue -h -u "$USER")
if [[ -n "$jobs" ]]; then echo "Queue occupied. No submission. $jobs" >&2; exit 1; fi
echo "Queue empty" >&2
opts=(--account="$account" --gres=gpu:1 --constraint=h100 --cpus-per-task=8 --mem=96G)
case "$1" in
  check) echo "All four checkpoint files present";;
  serve) exec srun "${opts[@]}" --time=00:35:00 --job-name=pi35-live env/bin/python -u vla/server.py ;;
  session) exec srun "${opts[@]}" --time=00:35:00 --job-name=vla-live bash vla/live.sh ;;
  smoke|train)
    steps=20000; duration=24:00:00
    if [[ $1 == smoke ]]; then steps=4; duration=00:30:00; fi
    export SMOL_STEPS=$steps
    sbatch "${opts[@]}" --job-name="smol-$1" --time="$duration" -o smol-%j.log --wrap='exec smol-env/bin/python -u vla/smol_train.py --steps "$SMOL_STEPS" --out runs/smol-$SLURM_JOB_ID' ;;
esac
