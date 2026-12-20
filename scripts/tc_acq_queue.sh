#!/bin/bash
# Each lane takes over a GPU after its first training process exits.
set -euo pipefail
case "$1" in
  a03) first=a03; next=a05; peer=a04; export CUDA_VISIBLE_DEVICES=0 ;;
  a04) first=a04; next=a06; peer=a03; export CUDA_VISIBLE_DEVICES=1 ;;
  *) exit 2 ;;
esac
wait_for_artifact() {
  local file=$1 session=$2
  while [[ ! -s "$file" && ! -e "$file" ]]; do
    if ! tmux has-session -t "=$session" 2>/dev/null; then
      test -e "$file" || { echo "Missing $file after $session exited"; exit 1; }
    fi
    sleep 10
  done
}
benchmark() {
  local run=$1
  echo "$(date -Is) evaluating $run"
  if [[ ! -s experiments/$run/acq-v100/spacing/summary.json ]]; then
    bash scripts/tc_spacing.sh "$run" 2>&1 | tee -a "experiments/$run-spacing.log"
  fi
}
echo "$(date -Is) waiting for $first before $next"
wait_for_artifact "experiments/$first/acq-v100/training-complete" "tc-$first"
benchmark "$first"
options=()
if [[ $next == a06 ]]; then
  wait_for_artifact "experiments/$peer/acq-v100/spacing/summary.json" tc-a05-queue
  resize=$(bash scripts/tc_spacing.sh choose)
  [[ $resize == fit || $resize == stretch ]]
  echo "$(date -Is) A06 selected $resize"
  options=(--resize_mode "$resize")
fi
echo "$(date -Is) training $next"
if [[ ! -e experiments/$next/acq-v100/training-complete ]]; then
  bash scripts/tc_acq_train.sh "$next" "${options[@]}"
fi
benchmark "$next"
echo "$(date -Is) completed $next"
