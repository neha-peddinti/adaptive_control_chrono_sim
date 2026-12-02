#!/usr/bin/env bash
# Exp9: base controller (pure pursuit + diff drive) vs base + KNODE corrector
# vs base + f_known corrector, on the three shapes of exp7.
# Usage: scripts/run_exp9.sh [model_name=proprio_seed0]
set -e
cd "$(dirname "$0")/.."
source /opt/ros/humble/setup.bash
source ~/chrono_workspace/install/setup.bash
MODEL=${1:-proprio_seed0}
MAP=maps/patch_map_p0.4_s6_seed42.csv
~/knode-venv/bin/python -m knode.export_model "$MODEL"
declare -A SHAPE=(
  [straight]="-2.25 -4.0 75 8.3 0.25 33"
  [circle]="-1.5 -3.7 0 1.2 0.25 33"
  [figure8]="-1.5 -2.5 90 0.75 0.30 33"
)
mkdir -p data_collection/logs/run_logs
for mode in base knode fknown; do
  for sh in straight circle figure8; do
    bin/exp9_mpc_corrector knode/models/$MODEL $mode $MAP $sh ${SHAPE[$sh]} \
      > data_collection/logs/run_logs/exp9_${mode}_${sh}.log 2>&1 &
  done
  [ "$mode" = base ] || wait     # base runs are cheap; MPC runs 3 at a time
done
wait
grep -h "Done" data_collection/logs/run_logs/exp9_*.log
