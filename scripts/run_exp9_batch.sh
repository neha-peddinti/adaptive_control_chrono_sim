#!/usr/bin/env bash
# Exp9 batch: every placement in knode/exp9_batch_plan.csv (knode.plan_exp9_batch)
# x {original controller, + f_known corrector, + KNODE corrector}, 4 runs at a time.
# Finished runs (log has "Done (duration reached)") are skipped, so it can be resumed.
# Usage: scripts/run_exp9_batch.sh [model=proprio_seed0] [parallel=4]
set -e
cd "$(dirname "$0")/.."
source /opt/ros/humble/setup.bash
source ~/chrono_workspace/install/setup.bash
MODEL=${1:-proprio_seed0}; PAR=${2:-4}
MAP=maps/patch_map_p0.4_s6_seed42.csv
LOGD=data_collection/logs/run_logs
mkdir -p $LOGD
~/knode-venv/bin/python -m knode.export_model "$MODEL"
jobs=$(mktemp)
for mode in knode fknown base; do          # slowest first
  tail -n +2 knode/exp9_batch_plan.csv | while IFS=, read -r id shape x y h size v dur rest; do
    log=$LOGD/exp9_${mode}_${id}.log
    grep -q "Done (duration reached)" "$log" 2>/dev/null && continue
    echo "bin/exp9_mpc_corrector knode/models/$MODEL $mode $MAP $shape $x $y $h $size $v $dur --run-id $id > $log 2>&1; echo \"\$(date +%T) $mode $id: \$(grep -h Done $log | cut -c1-45)\""
  done
done > "$jobs"
echo "$(wc -l < "$jobs") runs, $PAR at a time"
xargs -P "$PAR" -I{} bash -c "{}" < "$jobs"
rm -f "$jobs"
