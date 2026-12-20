#!/bin/bash
set -euo pipefail
case "$1:${2:-}" in
  0:robust) runs=(f04) ;;
  1:robust) runs=(f05 f06) ;;
  0:) runs=(f01) ;;
  1:) runs=(f02) ;;
  1:f03)
    runs=(f03)
    echo "$(date -Is) waiting for F02 on GPU 1"
    while tmux has-session -t '=tc-triplet-1' 2>/dev/null; do sleep 15; done
    ;;
  *) exit 2 ;;
esac
export CUDA_VISIBLE_DEVICES=$1 HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
for run in "${runs[@]}"; do
  out=experiments/$run/triplet-v100
  if [[ -e $out/training-complete ]]; then continue; fi
  test ! -e "$out"
  while true; do
    pids=$(nvidia-smi -i "$1" --query-compute-apps=pid --format=csv,noheader)
    [[ -z $pids ]] && break
    sleep 15
  done
  echo "$(date -Is) checking $run"
  ./skp-env .venv/bin/python -u scripts/tc_triplet_smoke.py "$run"
  echo "$(date -Is) training $run"
  bash scripts/tc_train.sh "$run" --run_id triplet-v100 2>&1 | tee "experiments/$run-train.log"
  for variant in final best; do test -s "$out/fixed_split/predictions/validation_predictions_$variant.npz"; done
  for variant in last best; do test -s "$out/fixed_split/checkpoints/$variant.ckpt"; done
  touch "$out/training-complete"
  echo "$(date -Is) completed $run"
  CUDA_VISIBLE_DEVICES='' ./skp-env .venv/bin/python -Bu scripts/tc_boxes.py "$run" >"experiments/$run-box.log" 2>&1 || echo "$(date -Is) box scoring failed for $run"
done
