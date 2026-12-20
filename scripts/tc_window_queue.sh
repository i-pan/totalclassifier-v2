#!/bin/bash
set -euo pipefail
case "$1" in
  0) runs=(c05 c07) ;;
  1) runs=(c06 c08) ;;
  *) exit 2 ;;
esac
export CUDA_VISIBLE_DEVICES=$1 HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
while tmux has-session -t "=tc-next-$1" 2>/dev/null; do sleep 30; done
test "$(cat experiments/next-$1.exit)" = 0
for run in "${runs[@]}"; do test -f "experiments/$run/inputs-v100/training-complete"; done
while [[ -n $(nvidia-smi -i "$1" --query-compute-apps=pid --format=csv,noheader) ]]; do sleep 15; done
exec ./skp-env .venv/bin/python -Bu scripts/tc_window_eval.py "${runs[@]}"
