#!/usr/bin/env bash
# Exercise the launcher with fake Slurm commands, never on a cluster.
set -euo pipefail
export USER=mock
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
sed -e 's@/scratch/\$USER/roomrunner_latency@.@' -e 's@/opt/slurm/bin@./bin@' torch_vla.sh > "$tmp/launch"
cd "$tmp"
mkdir -p bin env/bin smol-env/bin smol-base roomrunner_stack/meta vla weights runs/pi05-26803835/step-035000
for f in env/bin/python smol-env/bin/python smol-base/{config.json,model.safetensors} roomrunner_stack/meta/info.json vla/{roomrunner_data,smol_train,server,filter_actions}.py weights/{model.safetensors,config.json} tokenizer.model training_limits.npy runs/pi05-26803835/{stats,splits}.json runs/pi05-26803835/step-035000/adapter_{model.safetensors,config.json};do echo x > "$f";done
echo '#!/bin/bash
case "$STATE" in error) exit 2;; busy) echo 123;; esac' > bin/squeue
echo '#!/bin/bash
echo "$0 $*" >> calls' > bin/srun
cp bin/srun bin/sbatch
echo '#!/bin/bash
exit 0' > bin/flock
chmod +x bin/*
for mode in serve smoke train; do
  for state in error busy;do
    if STATE=$state bash launch "$mode";then exit 1;fi
    test ! -e calls
  done
done
STATE=empty bash launch check
test ! -e calls
for mode in serve smoke train;do STATE=empty bash launch "$mode";done
test "$(wc -l < calls)" -eq 3
test "$(grep -c -- '--gres=gpu:1' calls)" -eq 3
echo "Queue checks passed"
