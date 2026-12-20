#!/bin/bash
set -euo pipefail
umask 077
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
exec 9>experiments/distill-v100.lock
flock -n 9 || exit 2
spec=experiments/distill-v100-teacher.json
echo "$(date -Is) waiting for I07 and I08, then selecting final EMA by internal ordered macro AP"
for i in 0 1; do
  while tmux has-session -t "=tc-teacher-$i" 2>/dev/null; do sleep 30; done
done
for run in i03 i04 i05 i06 i07 i08; do
  test -f "experiments/$run/scale-v100/training-complete" || { echo "Missing completed $run"; exit 1; }
done
CUDA_VISIBLE_DEVICES='' ./skp-env .venv/bin/python -Bu scripts/tc_distill.py select --file "$spec"

train_student(){
  export CUDA_VISIBLE_DEVICES=$1
  local run=$2 out=experiments/$2/distill-v100
  if [[ -e $out/training-complete ]]; then return; fi
  test ! -e "$out"
  while true; do
    pids=$(nvidia-smi -i "$1" --query-compute-apps=pid --format=csv,noheader)
    [[ -z $pids ]] && break
    sleep 20
  done
  echo "$(date -Is) checking $run"
  ./skp-env .venv/bin/python -Bu scripts/tc_distill.py "$run" --file "$spec"
  echo "$(date -Is) starting $run"
  bash scripts/tc_train.sh "$run" --run_id distill-v100 --kd_teacher "$spec" 2>&1 | tee "experiments/$run-train.log"
  for variant in final best; do test -s "$out/fixed_split/predictions/validation_predictions_$variant.npz"; done
  for variant in last best; do test -s "$out/fixed_split/checkpoints/$variant.ckpt"; done
  touch "$out/training-complete"
  CUDA_VISIBLE_DEVICES='' ./skp-env .venv/bin/python -Bu scripts/tc_boxes.py "$run" >"experiments/$run-box.log" 2>&1
  echo "$(date -Is) completed $run"
}
train_student 0 j01 >experiments/distill-0.log 2>&1 &
femto=$!
train_student 1 j02 >experiments/distill-1.log 2>&1 &
atto=$!
status=0
wait "$femto" || status=1
wait "$atto" || status=1
echo "$(date -Is) distillation queue exit status $status"
exit "$status"
