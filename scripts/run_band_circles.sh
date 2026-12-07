#!/usr/bin/env bash
# Circles on the band map (maps/band_map_seed_42.csv), matching main's baselines
# E1_circle_center (concentric with the bands, R = 2.24 m on the band-1/2 boundary)
# and E2_circle_offcenter (same circle, centre +1.5 m in x).  2 laps CCW from the
# bottom of the circle, v_ref 0.2 m/s; duration = path length / v_ref so the timed
# reference ends exactly at the path end.  Original controller, + f_known corrector
# and + KNODE corrector for each.  Resumable.
# Usage: scripts/run_band_circles.sh [model=proprio_seed0] [parallel=6]
set -e
cd "$(dirname "$0")/.."
source /opt/ros/humble/setup.bash
source ~/chrono_workspace/install/setup.bash
MODEL=${1:-proprio_seed0}; PAR=${2:-6}
MAP=maps/band_map_seed_42.csv
LOGD=data_collection/logs/run_logs; mkdir -p $LOGD
~/knode-venv/bin/python -m knode.export_model "$MODEL"
read CX CY < <(python3 -c "import json; c=json.load(open('maps/band_map_seed_42.json'))['center']; print(*c)")
R=2.24; V=0.2
DUR=$(python3 -c "import math; print(f'{2*2*math.pi*$R/$V:.3f}')")
declare -A START=(
  [E1]="$CX $(python3 -c "print($CY-$R)")"
  [E2]="$(python3 -c "print($CX+1.5)") $(python3 -c "print($CY-$R)")"
)
jobs=$(mktemp)
for mode in knode fknown base; do
  for e in E1 E2; do
    log=$LOGD/exp9_${mode}_band${e}.log
    grep -q "Done (duration reached)" "$log" 2>/dev/null && continue
    echo "bin/exp9_mpc_corrector knode/models/$MODEL $mode $MAP circle ${START[$e]} 0 $R $V $DUR --run-id band$e > $log 2>&1; echo \"\$(date +%T) $mode $e: \$(grep -h Done $log | cut -c1-45)\""
  done
done > "$jobs"
echo "$(wc -l < "$jobs") runs ($DUR s each), $PAR at a time"
xargs -P "$PAR" -I{} bash -c "{}" < "$jobs"
rm -f "$jobs"
