#!/bin/bash
set -euo pipefail
umask 077
export CUDA_VISIBLE_DEVICES=1 HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
echo "$(date -Is) queued g04 then g05 after H01 on GPU 1"
while tmux has-session -t '=tc-h-1' 2>/dev/null; do sleep 20; done
for run in g04 g05; do
  out=experiments/$run/sequence-v100
  if [[ -e $out/training-complete ]]; then continue; fi
  test ! -e "$out"
  while true; do
    pids=$(nvidia-smi -i 1 --query-compute-apps=pid --format=csv,noheader)
    [[ -z $pids ]] && break
    sleep 15
  done
  echo "$(date -Is) checking $run"
  ./skp-env .venv/bin/python -Bu scripts/tc_sequence_check.py "$run"
  echo "$(date -Is) training $run"
  bash scripts/tc_train.sh "$run" --run_id sequence-v100 2>&1 | tee "experiments/$run-train.log"
  for variant in final best; do test -s "$out/fixed_split/predictions/validation_predictions_$variant.npz"; done
  for variant in last best; do test -s "$out/fixed_split/checkpoints/$variant.ckpt"; done
  touch "$out/training-complete"
  echo "$(date -Is) completed $run"
  CUDA_VISIBLE_DEVICES='' ./skp-env .venv/bin/python -Bu scripts/tc_boxes.py "$run" >"experiments/$run-box.log" 2>&1 || echo "$(date -Is) box scoring failed for $run"
done
