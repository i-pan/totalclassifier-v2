#!/bin/bash
# Run after the corresponding control evaluation succeeds.
set -euo pipefail
case "$1" in
  0-d05) set -- 0; runs=(d05); eval_runs=(d05) ;;
  0) runs=(d02 d04); eval_runs=(d02 d04) ;;
  1) runs=(d01 d03); eval_runs=(c08 d01 d03) ;;
  *) exit 2 ;;
esac
wait_for=tc-window-$1
export CUDA_VISIBLE_DEVICES=$1 HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
echo "$(date -Is) waiting for $wait_for"
while tmux has-session -t "=$wait_for" 2>/dev/null; do sleep 5; done
test "$(cat experiments/window-$1.exit)" = 0
test "$(cat experiments/next-$1.exit)" = 0
while [[ -n $(nvidia-smi -i "$1" --query-compute-apps=pid --format=csv,noheader) ]]; do sleep 15; done
for run in "${runs[@]}"; do
  out=experiments/$run/slots-v100
  if [[ -e $out/training-complete ]]; then continue; fi
  test ! -e "$out"
  echo "$(date -Is) checking $run"
  ./skp-env .venv/bin/python -u scripts/tc_backbone_smoke.py cuda "$run"
  echo "$(date -Is) training $run"
  bash scripts/tc_train.sh "$run" --run_id slots-v100 2>&1 | tee "experiments/$run-train.log"
  for variant in final best; do test -s "$out/fixed_split/predictions/validation_predictions_$variant.npz"; done
  test -s "$out/fixed_split/checkpoints/last.ckpt"
  touch "$out/training-complete"
  echo "$(date -Is) completed $run"
done
echo "$(date -Is) evaluating slots on ${eval_runs[*]}"
./skp-env .venv/bin/python -Bu scripts/tc_window_eval.py --all-slots "${eval_runs[@]}"
echo "$(date -Is) evaluation complete"
