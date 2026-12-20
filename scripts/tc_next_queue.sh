#!/bin/bash
# Run after the corresponding control evaluation succeeds.
set -euo pipefail
case "$1" in
  0) marker=dose-b01-b03-b07; runs=(c01 c03 c05 c07 c09 c11) ;;
  1) marker=shortlist-stress; runs=(c02 c04 c06 c08 c10 c12) ;;
  *) exit 2 ;;
esac
wait_for=tc-short-$1
export CUDA_VISIBLE_DEVICES=$1 HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
echo "$(date -Is) waiting for $wait_for"
while tmux has-session -t "=$wait_for" 2>/dev/null; do sleep 5; done
test "$(cat experiments/short-$1.exit)" = 0
test -f "experiments/$marker/complete"
while [[ -n $(nvidia-smi -i "$1" --query-compute-apps=pid --format=csv,noheader) ]]; do sleep 15; done
for run in "${runs[@]}"; do
  out=experiments/$run/inputs-v100
  if [[ -e $out/training-complete ]]; then continue; fi
  test ! -e "$out"
  echo "$(date -Is) checking $run"
  ./skp-env .venv/bin/python -u scripts/tc_backbone_smoke.py cuda "$run"
  echo "$(date -Is) training $run"
  bash scripts/tc_train.sh "$run" --run_id inputs-v100 2>&1 | tee "experiments/$run-train.log"
  for variant in final best; do test -s "$out/fixed_split/predictions/validation_predictions_$variant.npz"; done
  test -s "$out/fixed_split/checkpoints/last.ckpt"
  touch "$out/training-complete"
  echo "$(date -Is) completed $run"
done
