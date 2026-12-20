#!/bin/bash
set -euo pipefail
case "$1" in
  0) runs=(e01 e03) ;;
  1) runs=(e02 e04) ;;
  *) exit 2 ;;
esac
export CUDA_VISIBLE_DEVICES=$1 HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
for run in "${runs[@]}"; do
  out=experiments/$run/clips-v100
  if [[ -e $out/training-complete ]]; then continue; fi
  test ! -e "$out"
  while [[ -n $(nvidia-smi -i "$1" --query-compute-apps=pid --format=csv,noheader) ]]; do sleep 15; done
  echo "$(date -Is) checking $run"
  ./skp-env .venv/bin/python -u scripts/tc_clip_smoke.py "$run"
  echo "$(date -Is) training $run"
  bash scripts/tc_train.sh "$run" --run_id clips-v100 2>&1 | tee "experiments/$run-train.log"
  for variant in final best; do test -s "$out/fixed_split/predictions/validation_predictions_$variant.npz"; done
  for variant in last best; do test -s "$out/fixed_split/checkpoints/$variant.ckpt"; done
  touch "$out/training-complete"
  echo "$(date -Is) completed $run"
  CUDA_VISIBLE_DEVICES='' ./skp-env .venv/bin/python -Bu scripts/tc_boxes.py "$run" >"experiments/$run-box.log" 2>&1 || echo "$(date -Is) box scoring failed for $run"
done
