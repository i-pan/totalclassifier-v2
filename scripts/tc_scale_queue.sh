#!/bin/bash
set -euo pipefail
umask 077
case "$1:${2:-}" in
  0:) runs=(i01 i02) ;;
  1:) runs=(i03) ;;
  0:extend) runs=(i04 i06) ;;
  1:extend) runs=(i05) ;;
  0:teachers) runs=(i07) ;;
  1:teachers) runs=(i08) ;;
  *) exit 2 ;;
esac
export CUDA_VISIBLE_DEVICES=$1 HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
echo "$(date -Is) queued ${runs[*]} on GPU $1 behind RSNA evaluation"
while tmux has-session -t "=tc-iso-$1" 2>/dev/null; do sleep 15; done
if [[ $1 == 1 ]]; then
  while tmux has-session -t '=tc-thick-z' 2>/dev/null; do sleep 15; done
fi
if [[ ${2:-} == extend ]]; then
  for session in tc-rscale-0 tc-bscale tc-rscale-score; do
    while tmux has-session -t "=$session" 2>/dev/null; do sleep 10; done
  done
fi
for run in "${runs[@]}"; do
  out=experiments/$run/scale-v100
  if [[ -e $out/training-complete ]]; then continue; fi
  test ! -e "$out"
  while true; do
    pids=$(nvidia-smi -i "$1" --query-compute-apps=pid --format=csv,noheader)
    [[ -z $pids ]] && break
    sleep 15
  done
  echo "$(date -Is) checking $run"
  check=tc_triplet_smoke
  if [[ $run == i0[678] ]]; then check=tc_auxiliary_check; fi
  ./skp-env .venv/bin/python -Bu "scripts/$check.py" "$run"
  echo "$(date -Is) training $run"
  bash scripts/tc_train.sh "$run" --run_id scale-v100 2>&1 | tee "experiments/$run-train.log"
  for variant in final best; do test -s "$out/fixed_split/predictions/validation_predictions_$variant.npz"; done
  for variant in last best; do test -s "$out/fixed_split/checkpoints/$variant.ckpt"; done
  touch "$out/training-complete"
  echo "$(date -Is) completed $run"
  CUDA_VISIBLE_DEVICES='' ./skp-env .venv/bin/python -Bu scripts/tc_boxes.py "$run" >"experiments/$run-box.log" 2>&1 || echo "$(date -Is) box scoring failed for $run"
done
