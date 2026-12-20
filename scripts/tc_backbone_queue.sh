#!/bin/bash
# Keep each device exclusive to either timing or training.
set -euo pipefail
case "$1" in
  0) wait_for=tc-bench-series; runs=(b01 b03 b05 b06) ;;
  1) wait_for=tc-compile; runs=(b02 b04 b08 b07) ;;
  *) exit 2 ;;
esac
export CUDA_VISIBLE_DEVICES=$1 HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
echo "$(date -Is) waiting for $wait_for"
while tmux has-session -t "=$wait_for" 2>/dev/null; do sleep 5; done
while [[ -n $(nvidia-smi -i "$1" --query-compute-apps=pid --format=csv,noheader) ]]; do sleep 15; done
for run in "${runs[@]}"; do
  out=experiments/$run/backbone-v100
  if [[ -e $out/training-complete ]]; then continue; fi
  test ! -e "$out"
  echo "$(date -Is) checking $run"
  ./skp-env .venv/bin/python -u scripts/tc_backbone_smoke.py cuda "$run"
  echo "$(date -Is) training $run"
  bash scripts/tc_train.sh "$run" --run_id backbone-v100 2>&1 | tee "experiments/$run-train.log"
  for variant in final best; do test -s "$out/fixed_split/predictions/validation_predictions_$variant.npz"; done
  test -s "$out/fixed_split/checkpoints/last.ckpt"
  touch "$out/training-complete"
  echo "$(date -Is) completed $run"
done
