#!/usr/bin/env python3
"""
Run the data-collection sweeps (exp0-exp5) in parallel, resumably.

Each job runs one experiment binary from <pkg>/bin with fixed arguments.
Its console output goes to data_collection/logs/run_logs/<job>.out and, on
success, a <job>.done marker is written so re-running the sweep skips it.
CSV logs land in data_collection/logs/ as usual.

Usage (source ROS and the workspace first):
    source /opt/ros/humble/setup.bash
    source ~/chrono_workspace/install/setup.bash

    python3 scripts/run_sweep.py --list                # show jobs + status
    python3 scripts/run_sweep.py --only exp6calib      # 4 short calibration runs first
    python3 scripts/run_sweep.py                       # exp6 calib + train + val
    python3 scripts/run_sweep.py --only exp0 exp5      # older experiments
    python3 scripts/run_sweep.py --only all            # everything
    python3 scripts/run_sweep.py --jobs 3              # parallel runs
    python3 scripts/run_sweep.py --force --only exp4   # redo finished jobs

Ctrl-C (or `kill <pid>`) stops all running jobs cleanly (they get SIGINT and
close their logs); finished jobs keep their .done markers, so you can resume.

Without tmux/screen, run it in the background with nohup so it survives
closing the terminal:
    nohup python3 -u scripts/run_sweep.py --only exp6train > sweep.log 2>&1 &
    echo $! > sweep.pid
    tail -f sweep.log                  # watch (Ctrl-C only stops tail)
    kill $(cat sweep.pid)              # stop the sweep

Sizing: each sim uses 4 threads; with --jobs 2 (default) on 8 cores each run
goes at about real time (after the active-domain fix of 2026-11-27), so a
120 s exp6 run takes ~2 min and the default 42-run exp6 sweep ~40 min.
"""

import argparse
import fcntl
import os
import signal
import subprocess
import sys
import time

PKG_DIR = os.environ.get("CHRONO_SIM_PKG_DIR",
                         os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
PKG_DIR = os.path.abspath(PKG_DIR)
BIN_DIR = os.path.join(PKG_DIR, "bin")
RUN_LOG_DIR = os.path.join(PKG_DIR, "data_collection", "logs", "run_logs")

# Wall-clock limit per job before it is stopped with SIGINT (s).
DEFAULT_TIMEOUT = 2 * 3600


# =============================================================================
# Job list
# =============================================================================
# Each job: (group, name, binary, [args]).  Names must be unique; they are the
# resume keys.  Edit these lists to change the sweep.

# exp6 (map trajectories) — the KNODE dataset.  Sizes: each run is
# EXP6_DURATION s of driving (~11 min wall at 120 s).
# Maps: patch maps from scripts/generate_terrain_map.py (soil stiffness AND
# strength follow the map, see StiffnessGridMap.h).  The first dataset used
# maps/gaussian_map_seed_{0,42}.csv with stiffness-only soil.
TRAIN_MAP = "maps/patch_map_p0.4_s6_seed0.csv"
VAL_MAP = "maps/patch_map_p0.4_s6_seed42.csv"
EXP6_DURATION = 120
N_TRAIN_ROUTES = 30          # ~1 h of driving, ~3 h wall at --jobs 2
N_VAL_ROUTES = 8             # ~16 min of driving
DEFAULT_GROUPS = ["exp6calib", "exp6train", "exp6val"]


def build_jobs():
    jobs = []

    def add(group, name, binary, args):
        jobs.append((group, name, binary, [str(a) for a in args]))

    # exp0 — straight line.  Stiff runs are used to fit tau_v for f_known.
    for kphi in (50000, 8000):
        for vel in (0.5, 1.0, 2.0):
            add("exp0", f"exp0_vel{vel}_kphi{kphi}", "exp0_straight_line", [vel, kphi])

    # exp1 — fixed-radius circle (training set)
    for kphi in (2000, 8000, 20000, 50000):
        add("exp1", f"exp1_kphi{kphi}_R2.0", "exp1_circle_sinkage", [kphi, 2.0])
    for radius in (1.0, 3.0):
        add("exp1", f"exp1_kphi8000_R{radius}", "exp1_circle_sinkage", [8000, radius])

    # exp2 — sustained turn vs Kphi (training set)
    for kphi in (2000, 5000, 8000, 20000, 50000):
        add("exp2", f"exp2_kphi{kphi}", "exp2_sinkage_vs_kphi", [kphi])

    # exp3 — alternating bands, polyline (HELD-OUT test set)
    for hi, lo, bw in [(50000, 50000, 2.0), (50000, 5000, 2.0), (50000, 8000, 2.0),
                       (50000, 15000, 2.0), (50000, 5000, 1.0), (50000, 5000, 3.0)]:
        add("exp3", f"exp3_{hi}_{lo}_bw{bw}", "exp3_alternating_stiffness", [hi, lo, bw])

    # exp3curve — alternating bands, S-curve (HELD-OUT test set)
    for hi, lo, bw in [(50000, 50000, 1.0), (5000, 5000, 1.0), (50000, 5000, 1.0),
                       (50000, 5000, 0.5), (50000, 5000, 2.0), (50000, 8000, 1.0),
                       (50000, 15000, 1.0)]:
        add("exp3curve", f"exp3curve_{hi}_{lo}_bw{bw}",
            "exp3_alternating_stiffness_curve", [hi, lo, bw])

    # exp4 — concentric rings (HELD-OUT test set)
    add("exp4", "exp4_concentric", "exp4_concentric_stiffness", [])

    # exp5 — random excitation (main training set)
    #   uniform terrain across the Kphi range, plus banded terrain
    for kphi in (3000, 5000, 8000, 15000, 30000, 50000):
        for seed in (0, 1):
            add("exp5", f"exp5_uniform_kphi{kphi}_seed{seed}",
                "exp5_random_excitation", [kphi, kphi, 2.0, seed, 120])
    for hi, lo, bw in [(50000, 5000, 2.0), (50000, 5000, 1.0),
                       (30000, 8000, 2.0), (50000, 15000, 2.0)]:
        for seed in (10, 11):
            add("exp5", f"exp5_bands_{hi}_{lo}_bw{bw}_seed{seed}",
                "exp5_random_excitation", [hi, lo, bw, seed, 120])

    # Job names include the map so datasets on different maps never share
    # .done markers.
    tm = os.path.splitext(os.path.basename(TRAIN_MAP))[0]
    vm = os.path.splitext(os.path.basename(VAL_MAP))[0]

    # exp6calib — same routes on uniform loose (level 0) and packed (level 1)
    # soil.  If these barely differ, the map gives KNODE nothing to learn.
    for level in (0.0, 1.0):
        for seed in (1000, 1001):
            add("exp6calib", f"exp6calib_u{level:.2f}_seed{seed}",
                "exp6_map_trajectories", [TRAIN_MAP, seed, 60, level])

    # exp6train / exp6val — random routes on the training / validation map.
    # Seeds differ between the maps so no route is repeated.
    for seed in range(N_TRAIN_ROUTES):
        add("exp6train", f"exp6train_{tm}_seed{seed}",
            "exp6_map_trajectories", [TRAIN_MAP, seed, EXP6_DURATION])
    for seed in range(500, 500 + N_VAL_ROUTES):
        add("exp6val", f"exp6val_{vm}_seed{seed}",
            "exp6_map_trajectories", [VAL_MAP, seed, EXP6_DURATION])

    names = [j[1] for j in jobs]
    assert len(names) == len(set(names)), "duplicate job names"
    return jobs


# =============================================================================
# Runner
# =============================================================================

def done_marker(name):
    return os.path.join(RUN_LOG_DIR, name + ".done")


def status(name):
    if os.path.exists(done_marker(name)):
        return "done"
    if os.path.exists(os.path.join(RUN_LOG_DIR, name + ".out")):
        return "incomplete"
    return "pending"


def _stop_on_signal(signum, frame):
    raise KeyboardInterrupt


def main():
    # Stop cleanly on SIGINT (Ctrl-C) and SIGTERM (plain `kill`), even when
    # started in the background where SIGINT may be ignored by default.
    signal.signal(signal.SIGINT, _stop_on_signal)
    signal.signal(signal.SIGTERM, _stop_on_signal)
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", nargs="+", metavar="GROUP",
                    help="groups to run: exp6calib exp6train exp6val (default), or "
                         "exp0 exp1 exp2 exp3 exp3curve exp4 exp5, or 'all'")
    ap.add_argument("--jobs", type=int, default=2, help="parallel runs (default 2)")
    ap.add_argument("--force", action="store_true", help="re-run finished jobs")
    ap.add_argument("--list", action="store_true", help="list jobs and exit")
    ap.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT,
                    help=f"wall-clock limit per job in s (default {DEFAULT_TIMEOUT})")
    args = ap.parse_args()

    jobs = build_jobs()
    if not args.only:
        args.only = DEFAULT_GROUPS
    if args.only != ["all"]:
        unknown = set(args.only) - {j[0] for j in jobs}
        if unknown:
            sys.exit(f"unknown group(s): {', '.join(sorted(unknown))}")
        jobs = [j for j in jobs if j[0] in args.only]

    os.makedirs(RUN_LOG_DIR, exist_ok=True)

    if args.list:
        for group, name, binary, a in jobs:
            print(f"{status(name):10s} {group:9s} {name:40s} {binary} {' '.join(a)}")
        counts = {}
        for j in jobs:
            counts[status(j[1])] = counts.get(status(j[1]), 0) + 1
        print("\n" + ", ".join(f"{v} {k}" for k, v in sorted(counts.items())))
        return

    # Only one sweep at a time: two runners would launch the same jobs and
    # truncate each other's CSV / .out files (seen 2026-11-27).
    lock = open(os.path.join(RUN_LOG_DIR, ".sweep.lock"), "w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        sys.exit("Another run_sweep.py is already running (lock: run_logs/.sweep.lock). "
                 "Stop it first, or check with: pgrep -fa run_sweep")

    if "AMENT_PREFIX_PATH" not in os.environ:
        sys.exit("ROS is not sourced. Run:\n"
                 "  source /opt/ros/humble/setup.bash\n"
                 "  source ~/chrono_workspace/install/setup.bash")

    todo = [j for j in jobs if args.force or status(j[1]) != "done"]
    missing = sorted({j[2] for j in todo if not os.path.exists(os.path.join(BIN_DIR, j[2]))})
    if missing:
        sys.exit(f"missing binaries in {BIN_DIR}: {', '.join(missing)} (run colcon build)")

    print(f"{len(todo)} job(s) to run, {args.jobs} at a time "
          f"({len(jobs) - len(todo)} already done)")
    if not todo:
        return

    running = {}   # name -> (Popen, start_time, out_file)
    queue = list(todo)
    failed = []
    t0 = time.time()

    def launch(job):
        group, name, binary, a = job
        out = open(os.path.join(RUN_LOG_DIR, name + ".out"), "w")
        if os.path.exists(done_marker(name)):
            os.remove(done_marker(name))
        p = subprocess.Popen([os.path.join(BIN_DIR, binary)] + a,
                             cwd=PKG_DIR, stdout=out, stderr=subprocess.STDOUT)
        running[name] = (p, time.time(), out)
        print(f"[{time.strftime('%H:%M:%S')}] start  {name}")

    try:
        while queue or running:
            while queue and len(running) < args.jobs:
                launch(queue.pop(0))
            time.sleep(2)
            for name, (p, start, out) in list(running.items()):
                elapsed = time.time() - start
                if p.poll() is None:
                    if elapsed > args.timeout:
                        print(f"[{time.strftime('%H:%M:%S')}] TIMEOUT {name}; stopping")
                        p.send_signal(signal.SIGINT)
                    continue
                out.close()
                del running[name]
                if p.returncode == 0:
                    open(done_marker(name), "w").close()
                    print(f"[{time.strftime('%H:%M:%S')}] done   {name} ({elapsed / 60:.1f} min)")
                else:
                    failed.append(name)
                    print(f"[{time.strftime('%H:%M:%S')}] FAILED {name} (exit {p.returncode}); "
                          f"see run_logs/{name}.out")
    except KeyboardInterrupt:
        print("\nInterrupted: stopping running jobs...")
        for p, _, out in running.values():
            if p.poll() is None:
                p.send_signal(signal.SIGINT)
        for p, _, out in running.values():
            try:
                p.wait(timeout=30)
            except subprocess.TimeoutExpired:
                p.kill()
            out.close()
        sys.exit(1)

    print(f"\nFinished in {(time.time() - t0) / 3600:.2f} h. "
          f"{len(todo) - len(failed)} ok, {len(failed)} failed.")
    if failed:
        print("Failed: " + ", ".join(failed))
        sys.exit(1)


if __name__ == "__main__":
    main()
