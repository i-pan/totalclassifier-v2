#!/bin/bash
set -euo pipefail
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
for variant in fast balanced large; do
    for mode in native single soft lung; do
        ./skp-env env PYTHONPATH=inference .venv/bin/python -u scripts/tc_evaluate.py "$1" "$variant" dev --mode "$mode"
    done
done
