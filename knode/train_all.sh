#!/usr/bin/env bash
# Train the four KNODE variants, two at a time (4 threads each on 8 cores).
# Usage: bash knode/train_all.sh [seed]
# Logs:  knode/models/logs/<features>_seed<seed>.log   (tail -f to watch)
set -e
cd "$(dirname "$0")/.."
PY=~/knode-venv/bin/python
SEED=${1:-0}
if pgrep -f -- "-m knode\.train " >/dev/null; then
    echo "knode.train is already running:"; pgrep -af -- "-m knode\.train "; exit 1
fi
mkdir -p knode/models/logs
run() { $PY -m knode.train --features "$1" --seed "$SEED" --threads 4 \
          > "knode/models/logs/${1/+/_}_seed${SEED}.log" 2>&1; }
run none    & run proprio         & wait
run terrain & run proprio+terrain & wait
column -s, -t knode/models/summary.csv
