#!/usr/bin/env bash
# One Slurm task, one model process at a time. Wait for the next selection
# only after the old process has exited and released its CUDA context.
set -euo pipefail
while true; do
  echo SELECT
  IFS= read -r model || exit 0
  case "$model" in
    pi35) env/bin/python -u vla/server.py ;;
    smol20|smol55|smol60) smol-env/bin/python -u vla/smol_server.py "$model" ;;
    *) exit 2 ;;
  esac
done
