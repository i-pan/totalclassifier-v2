#!/bin/bash
set -euo pipefail
root=$(./skp-env .venv/bin/python -c 'from skp.paths import project_path; print(project_path("SKP_EXPERIMENTS_DIR"))')
spec="$root/distill-v100-teacher.json"
case "$1" in
  i07) family=scale-v100; extra=();;
  k01|l02) family=mobile-v100; extra=(--kd_teacher "$spec"); test -s "$spec";;
  *) exit 2;;
esac
name=$1
if [[ "$1" != i07 ]]; then
    ./skp-env .venv/bin/python scripts/tc_distill.py i07 --file "$spec"
fi
shift
out="$root/$name/$family"
test ! -e "$out" || { echo "Existing run: $out" >&2; exit 1; }
bash scripts/tc_train.sh "$name" --run_id "$family" "${extra[@]}" "$@" 2>&1 | tee "$root/$name-training.log"
test -s "$out/fixed_split/checkpoints/last.ckpt"
test -s "$out/fixed_split/predictions/validation_predictions_final.npz"
touch "$out/training-complete"
if [[ "$name" == i07 ]]; then
    ./skp-env .venv/bin/python scripts/tc_distill.py i07 --file "$spec"
fi
