#!/bin/bash
set -euo pipefail
umask 077
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
echo "$(date -Is) waiting for F04, F05, F06 exports"
while tmux has-session -t '=tc-robust-0' 2>/dev/null || tmux has-session -t '=tc-robust-1' 2>/dev/null; do sleep 30; done
for run in f04 f05 f06; do
  test -e "experiments/$run/triplet-v100/training-complete" || { echo "Missing $run exports"; exit 1; }
done
for lane in 0 1; do
  while true; do
    pids=$(nvidia-smi -i 1 --query-compute-apps=pid --format=csv,noheader)
    [[ -z $pids ]] && break
    sleep 30
  done
  echo "$(date -Is) inference shard $lane"
  CUDA_VISIBLE_DEVICES=1 ./skp-env .venv/bin/python -Bu ../scripts/rsna_robust_infer.py "$lane"
done
echo "$(date -Is) paired comparison"
../../pe/.venv/bin/python -Bu ../scripts/rsna_robust_score.py
echo "$(date -Is) complete"
