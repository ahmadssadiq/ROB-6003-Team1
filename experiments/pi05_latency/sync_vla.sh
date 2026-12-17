#!/usr/bin/env bash
# Stream only the code through one authenticated SSH connection.
set -euo pipefail
cd "$(dirname "$0")"
[[ ${1:-} =~ ^[a-z]+[0-9]+$ ]] || { echo "Usage: bash sync_vla.sh NETID" >&2; exit 2; }
tar cf - torch_vla.sh live.sh models.py smol_server.py server.py filter_actions.py roomrunner_data.py smol_train.py |
  ssh -T -o StrictHostKeyChecking=yes "$1@login.torch.hpc.nyu.edu" '
    set -eu
    cd /scratch/$USER/roomrunner_latency
    mkdir -p vla
    tar xf - -C vla
    bash vla/torch_vla.sh check
  '
