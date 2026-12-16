#!/bin/bash
set -eu
export PATH="/opt/slurm/bin:$PATH"
cd "/scratch/$USER/roomrunner_latency"
source_dir="runs/pi05-26798775"
for file in "$source_dir"/{splits,stats}.json "$source_dir"/validation.jsonl "$source_dir"/step-022000/{adapter_model.safetensors,progress.pt} continue_training.py microbatch.py train.py filter_actions.py roomrunner_data.py weights/model.safetensors tokenizer.model roomrunner_stack/meta/info.json; do
    test -s "$file" || { echo "Missing $file" >&2; exit 1; }
done
test -x env/bin/python
jobs=$(squeue -h -u "$USER")
if [ -n "$jobs" ]; then
    echo "Existing jobs, stopping: $jobs" >&2
    exit 1
fi
echo QUEUE_CLEAR
sbatch --account=torch_pr_1478_tandon_priority --job-name=pi05-60k --constraint=h100 --gres=gpu:1 --time=24:00:00 --mem=96G --cpus-per-task=8 -o pi05-%j.log --wrap='export HF_HOME="$PWD/cache/hf" HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4; exec env/bin/python -u continue_training.py --benchmark --resume runs/pi05-26798775/step-022000 --out runs/pi05-$SLURM_JOB_ID'
