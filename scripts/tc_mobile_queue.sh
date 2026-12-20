#!/bin/bash
set -euo pipefail
umask 077
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
case "${2:-mobile}-$1" in
  matched-0) runs=(l03);;
  matched-1) runs=(l04);;
  atto-0) runs=(l01);;
  atto-1) runs=(l02);;
  mobile-0) runs=(k01 k02);;
  mobile-1) runs=(k03);;
  *) exit 2;;
esac
root=$(./skp-env .venv/bin/python -B -c 'from skp.paths import project_path; print(project_path("SKP_EXPERIMENTS_DIR"))')
exec 9>"$root/mobile-$1.lock"
flock -n 9 || exit 2
spec="$root/distill-v100-teacher.json"
export CUDA_VISIBLE_DEVICES=$1
for run in "${runs[@]}"; do
  out="$root/$run/mobile-v100"
  if [[ -f "$out/training-complete" ]]; then continue; fi
  test ! -e "$out"
  while [[ -n $(nvidia-smi -i "$1" --query-compute-apps=pid --format=csv,noheader) ]]; do sleep 15; done
  echo "$(date -Is) checking $run"
  ./skp-env .venv/bin/python -Bu scripts/tc_mobile_check.py "$run"
  echo "$(date -Is) training $run"
  bash scripts/tc_train.sh "$run" --run_id mobile-v100 --kd_teacher "$spec" 2>&1 | tee "$root/$run-train.log"
  for tag in final best; do test -s "$out/fixed_split/predictions/validation_predictions_$tag.npz"; done
  for tag in last best; do test -s "$out/fixed_split/checkpoints/$tag.ckpt"; done
  touch "$out/training-complete"
  CUDA_VISIBLE_DEVICES='' ./skp-env .venv/bin/python -Bu scripts/tc_boxes.py "$run" >"$root/$run-box.log" 2>&1
  echo "$(date -Is) completed $run"
done
