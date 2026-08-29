#!/bin/bash
# Pull the GPU host's prediction log back to the CPU cluster for merging and
# scoring.
#
# Run this ON THE CPU CLUSTER once the self-served roster has finished. Results
# are small; nothing else needs to come back.
#
#   LAMBDA_HOST=ubuntu@<instance-address> bash scripts/gpu/fetch_results.sh
set -euo pipefail

CANYONBENCH_DATA="${CANYONBENCH_DATA:-/scratch/network/$USER/canyonbench-trace-data}"
LAMBDA_HOST="${LAMBDA_HOST:?set LAMBDA_HOST=ubuntu@<lambda-ip>}"
LAMBDA_ROOT="${LAMBDA_ROOT:-/lambda/canyonbench}"
DESTINATION="$CANYONBENCH_DATA/runs/lambda"

mkdir -p "$DESTINATION"
rsync -avh --partial --info=progress2 \
  "$LAMBDA_HOST:$LAMBDA_ROOT/results/" "$DESTINATION/"

if [ ! -f "$DESTINATION/predictions.jsonl" ]; then
  echo "No predictions.jsonl arrived; check $LAMBDA_ROOT/logs on the instance." >&2
  exit 1
fi

echo "$(wc -l < "$DESTINATION/predictions.jsonl") prediction rows in $DESTINATION"
echo "FETCH OK. The Lambda instance can now be terminated."
