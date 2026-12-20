#!/bin/bash
set -euo pipefail
run=$1
shift
id=acq-v100
out=experiments/$run/$id
test ! -e "$out"
bash scripts/tc_train.sh "$run" --run_id "$id" "$@" 2>&1 | tee "experiments/$run-train.log"
test -s "$out/fixed_split/predictions/validation_predictions_final.npz"
touch "$out/training-complete"
