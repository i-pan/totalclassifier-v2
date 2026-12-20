#!/bin/bash
set -euo pipefail
lane=$1
case $lane in
  0) runs=(a07 a09 a11) ;;
  1) runs=(a08 a10 a12) ;;
  *) exit 2 ;;
esac
export CUDA_VISIBLE_DEVICES=$lane OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
for run in "${runs[@]}"; do
    echo "$(date -Is) starting $run"
    bash scripts/tc_acq_train.sh "$run"
    echo "$(date -Is) finished $run"
done
echo "$(date -Is) evaluating ${runs[*]}"
./skp-env .venv/bin/python -Bu ../scripts/rsna_dose.py "${runs[@]}"
echo "$(date -Is) completed lane $lane"
