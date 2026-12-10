#!/usr/bin/env bash
# Exp10 switchback: long random snaking paths with hairpin turns on the random patch map.
# Paths come from knode/make_switchback.py (maps/paths/<name>.csv). Same controller and
# sensing as run_exp10.sh. Finished runs are skipped, so it can be resumed.
# Usage: scripts/run_exp10_switchback.sh ["switchback_s42 switchbackw_s1 ..."] ["1 0"] [seed=42]
#                                        [modes="knode dob fknown"] [v=0.28] [parallel=4]
set -e
cd "$(dirname "$0")/.."
source /opt/ros/humble/setup.bash
source ~/chrono_workspace/install/setup.bash
PATHS=${1:-switchback_s42}; NOISES=${2:-1}; SEED=${3:-42}; MODES=${4:-"knode dob fknown"}; V=${5:-0.28}; PAR=${6:-4}
MODEL=proprio_seed0; GYRO=adis16470
LOGD=data_collection/logs/run_logs; mkdir -p $LOGD
PATCH=maps/patch_map_p0.4_s6_seed42.csv
jobs=$(mktemp)
for name in $PATHS; do
  PATHF=maps/paths/${name}.csv
  [ -f "$PATHF" ] || { echo "missing $PATHF (run knode.make_switchback)"; exit 1; }
  read X0 Y0 H0 DUR < <(python3 - "$PATHF" "$V" <<'PY'
import sys, math, csv
P = [tuple(map(float, r)) for r in list(csv.reader(open(sys.argv[1])))[1:]]
L = sum(math.dist(P[i], P[i + 1]) for i in range(len(P) - 1))
h = math.degrees(math.atan2(P[5][1] - P[0][1], P[5][0] - P[0][0]))
print(P[0][0], P[0][1], f"{h:.2f}", f"{2 + L / float(sys.argv[2]):.3f}")
PY
)
  for NOISE in $NOISES; do
    TAG=n${NOISE}_${GYRO}_s${SEED}
    for mode in $MODES; do
      log=$LOGD/exp10_${mode}_${name}_${TAG}.log
      grep -q "Done (duration reached)" "$log" 2>/dev/null && continue
      echo "bin/exp10_noisy_compare knode/models/$MODEL $mode $PATCH $PATHF $X0 $Y0 $H0 0 $V $DUR --noise $NOISE --seed $SEED --gyro $GYRO --run-id ${name}_${TAG} > $log 2>&1"
    done
  done
done > "$jobs"
# KNODE runs are the slow ones: start them first
sort -t' ' -k3,3r "$jobs" | awk '{print ($3=="knode"?0:1) "\t" $0}' | sort -s -k1,1n | cut -f2- > "$jobs.s"
echo "$(wc -l < "$jobs.s") runs, $PAR at a time"
xargs -P "$PAR" -I{} bash -c "{}" < "$jobs.s"
rm -f "$jobs" "$jobs.s"
echo "all done"
