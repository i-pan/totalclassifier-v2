#!/bin/bash
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
export MLFLOW_TRACKING_URI=$(sed -n 's/^MLFLOW_TRACKING_URI=//p' .env)
export TC_RUN=$(date +%Y%m%d-%H%M%S)
./skp-env .venv/bin/python -m skp.tc.geometry 2>&1 | tee "experiments/a00_geometry-$TC_RUN.log"
