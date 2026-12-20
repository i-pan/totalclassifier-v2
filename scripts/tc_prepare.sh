#!/bin/bash
# Run once from the SKPv2 checkout after extracting the official CT v3 archive.
set -euo pipefail
umask 077
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
function run_preparation {
    ./skp-env .venv/bin/python -u -m "skp.tc.prepare.$1" "${@:2}"
}
root=$(./skp-env .venv/bin/python -c 'from skp.tc.identity import BUILD; print(BUILD)')
if [[ ! -e "$root/versions/v1.0.0" ]]; then
    run_preparation cache --workers "${1:-4}"
    if [[ ! -s "$root/staging/v1.0.0/projection.json" ]]; then
        run_preparation project --workers "${1:-4}"
    fi
    run_preparation release v1.0.0 --notes "Audited TotalSegmentator CT v3.0.0, portable build"
fi
run_preparation verify --full
./skp-env .venv/bin/python -u scripts/tc_pack.py --workers "${1:-4}"
