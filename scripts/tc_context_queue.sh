#!/bin/bash
set -euo pipefail
umask 077
case "$1:$2" in
  0:g) runs=(g01 g03) ;;
  1:g) runs=(g02) ;;
  0:h) runs=(h02) ;;
  1:h) runs=(h01) ;;
  *) exit 2 ;;
esac
if [[ $2 == g ]]; then
  family=sequence-v100
  check=scripts/tc_sequence_check.py
else
  family=auxiliary-v100
  check=scripts/tc_auxiliary_check.py
  echo "$(date -Is) waiting for G jobs on GPU $1"
  while tmux has-session -t "=tc-g-$1" 2>/dev/null; do sleep 20; done
fi
export CUDA_VISIBLE_DEVICES=$1 HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
for run in "${runs[@]}"; do
  out=experiments/$run/$family
  if [[ -e $out/training-complete ]]; then continue; fi
  test ! -e "$out"
  while true; do
    pids=$(nvidia-smi -i "$1" --query-compute-apps=pid --format=csv,noheader)
    [[ -z $pids ]] && break
    sleep 15
  done
  echo "$(date -Is) checking $run"
  ./skp-env .venv/bin/python -Bu "$check" "$run"
  echo "$(date -Is) training $run"
  bash scripts/tc_train.sh "$run" --run_id "$family" 2>&1 | tee "experiments/$run-train.log"
  for variant in final best; do test -s "$out/fixed_split/predictions/validation_predictions_$variant.npz"; done
  for variant in last best; do test -s "$out/fixed_split/checkpoints/$variant.ckpt"; done
  touch "$out/training-complete"
  echo "$(date -Is) completed $run"
  CUDA_VISIBLE_DEVICES='' ./skp-env .venv/bin/python -Bu scripts/tc_boxes.py "$run" >"experiments/$run-box.log" 2>&1 || echo "$(date -Is) box scoring failed for $run"
done
