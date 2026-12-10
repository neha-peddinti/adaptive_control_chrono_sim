#!/usr/bin/env bash
# Exp10: common comparison under sensor noise (src/experiments/exp10_noisy_compare.cpp).
# Same controller for every mode (pure pursuit + MPPI twist corrector); modes differ
# only in the corrector's model: base (none), fknown (shared baseline), dob, knode.
#   bandE1  band map, circle R 2.24 concentric with the bands (main's E1), 5 laps, 0.2 m/s
#   bandE2  band map, same circle shifted +1.5 m in x (main's E2), 5 laps, 0.2 m/s
#   fig8    random patch map (val map), figure-8 R 1.0 at placement bf1, 0.28 m/s
# Duration = 2 s hold (1 s settle + 1 s gyro calibration) + reference length / v_ref (time based).
# Finished runs are skipped, so it can be resumed.
# Usage: scripts/run_exp10.sh [model=proprio_seed0] [parallel=4] [noise=1] [seed=42] [gyro=adis16470]
#   noise 0 = noise-free sensing (quantisation and VO latency remain); gyro: adis16470 | placeholder
set -e
cd "$(dirname "$0")/.."
source /opt/ros/humble/setup.bash
source ~/chrono_workspace/install/setup.bash
MODEL=${1:-proprio_seed0}; PAR=${2:-4}; NOISE=${3:-1}; SEED=${4:-42}; GYRO=${5:-adis16470}
LOGD=data_collection/logs/run_logs; mkdir -p $LOGD
~/knode-venv/bin/python -m knode.export_model "$MODEL"
BAND=maps/band_map_seed_42.csv
PATCH=maps/patch_map_p0.4_s6_seed42.csv
read CX CY < <(python3 -c "import json; c=json.load(open('maps/band_map_seed_42.json'))['center']; print(*c)")
R=2.24; V=0.2
DUR=$(python3 -c "import math; print(f'{2 + 5*2*math.pi*$R/$V:.3f}')")
Y0=$(python3 -c "print($CY-$R)")
X2=$(python3 -c "print($CX+1.5)")
IFS=, read -r _ _ FX FY FH FS FV FD _ < <(grep '^bf1,' knode/exp9_batch_plan.csv)
FD=$(python3 -c "print($FD + 2)")
declare -A RUN=(
  [bandE1]="$BAND circle $CX $Y0 0 $R $V $DUR"
  [bandE2]="$BAND circle $X2 $Y0 0 $R $V $DUR"
  [fig8]="$PATCH figure8 $FX $FY $FH $FS $FV $FD"
)
TAG=n${NOISE}_${GYRO}_s${SEED}
jobs=$(mktemp)
for id in fig8 bandE1 bandE2; do
  for mode in knode dob fknown base; do
    log=$LOGD/exp10_${mode}_${id}_${TAG}.log
    grep -q "Done (duration reached)" "$log" 2>/dev/null && continue
    echo "bin/exp10_noisy_compare knode/models/$MODEL $mode ${RUN[$id]} --noise $NOISE --seed $SEED --gyro $GYRO --run-id ${id}_${TAG} > $log 2>&1; echo \"\$(date +%T) $mode $id: \$(grep -h Done $log | cut -c1-45)\""
  done
done > "$jobs"
echo "$(wc -l < "$jobs") runs, $PAR at a time"
xargs -P "$PAR" -I{} bash -c "{}" < "$jobs"
rm -f "$jobs"
