#!/bin/bash
set -eu
export PATH="/opt/slurm/bin:$PATH"
cd "/scratch/$USER/roomrunner_latency"
for file in weights/model.safetensors weights/config.json tokenizer.model roomrunner_stack/meta/info.json train.py roomrunner_data.py train.sbatch; do
    test -s "$file" || { echo "Missing $file" >&2; exit 1; }
done
test -x env/bin/python
jobs=$(squeue -h -u "$USER")
if [ -n "$jobs" ]; then
    echo "Existing jobs, stopping: $jobs" >&2
    exit 1
fi
sbatch train.sbatch "$@"
