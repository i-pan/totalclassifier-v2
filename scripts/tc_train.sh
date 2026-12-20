#!/bin/bash
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 NO_ALBUMENTATIONS_UPDATE=1
if [[ -z "${MLFLOW_TRACKING_URI:-}" ]]; then export MLFLOW_TRACKING_URI=$(sed -n 's/^MLFLOW_TRACKING_URI=//p' .env); fi
exec ./skp-env .venv/bin/skp-train "$@" --devices 1 --strategy auto --no_sync_batchnorm --precision bf16-mixed --gradient_clip_val 1.0
