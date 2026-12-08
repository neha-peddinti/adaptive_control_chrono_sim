"""Run one trial: one baseline, one seed, one experiment config.

    python3 -m baselines.runs.run_single baselines/configs/experiments/E1_circle_center.yaml --baseline B0 --seed 42

Writes results/baselines/<experiment>/trials/<baseline>__s<seed>/:
    config.yaml       resolved settings for this trial
    control_log.csv   one row per control step (truth, measurements, estimate, model, command); flushed every row
    sim_truth.csv     100 Hz ground truth from the sim (sinkage, torque, Kphi under each wheel)
    sim_stdout.log    sim console output
    metrics.json      summary metrics (written at the end)
"""

import argparse
import math
import time
from pathlib import Path

import numpy as np

from baselines.analysis import metrics as metrics_mod
from baselines.common import RESULTS_ROOT, CsvLogger, load_yaml, resolve, save_json, save_yaml
from baselines.control.mpc import MPC
from baselines.models import make_model
from baselines.paths.reference import path_from_config
from baselines.sensing.estimator import Estimator
from baselines.sensing.sensors import Sensors
from baselines.sim_interface.bridge import SimProcess
from baselines.terrain.maps import load_map

PROGRESS_EVERY = 10.0   # s of sim time between console progress lines


def trial_dir(exp_name, baseline, seed):
    return RESULTS_ROOT / exp_name / "trials" / f"{baseline}__s{seed}"


def run_trial(exp_cfg, baseline, seed, noise_scale=None, out_dir=None, quiet=False, max_sim_time=None):
    sensors_cfg = load_yaml("baselines/configs/sensors.yaml")
    mpc_cfg = load_yaml("baselines/configs/mpc.yaml")
    models_cfg = load_yaml("baselines/configs/models.yaml")
    sim_cfg = load_yaml("baselines/configs/sim.yaml")
    noise_scale = exp_cfg.get("noise_scale", 1.0) if noise_scale is None else noise_scale
    out_dir = out_dir or trial_dir(exp_cfg["name"], baseline, seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    for stale in ("metrics.json",):
        (out_dir / stale).unlink(missing_ok=True)

    smap = load_map(exp_cfg["map"])
    path = path_from_config(exp_cfg["path"], smap)
    dt, v_ref, N = mpc_cfg["dt"], mpc_cfg["v_ref"], mpc_cfg["horizon"]
    start = path.start_pose()
    save_yaml({"experiment": exp_cfg, "baseline": baseline, "seed": seed, "noise_scale": noise_scale,
               "path_length": path.length, "lap_length": path.lap_length, "start_pose": list(start),
               "sensors": sensors_cfg, "mpc": mpc_cfg, "models": models_cfg, "sim": sim_cfg},
              out_dir / "config.yaml")

    model = make_model(baseline, models_cfg)
    mpc = MPC(mpc_cfg)
    sensors = Sensors(sensors_cfg, noise_scale, seed, dt)
    est = Estimator(start, dt, sensors_cfg["visual_odometry"]["latency_steps"])
    tag = f"[{exp_cfg['name']} {baseline} s{seed}]"
    t_max = path.length / v_ref * 1.5 + 30.0
    if max_sim_time:
        t_max = min(t_max, max_sim_time)   # for quick smoke tests
    log = CsvLogger(out_dir / "control_log.csv")
    wall0 = time.time()

    with SimProcess(resolve(exp_cfg["map"]), start, out_dir, dt, sim_cfg) as sim:
        truth = sim.read_truth()
        t0 = truth["t"]
        n_calib = int(round(sensors_cfg["estimator"]["calibration_time"] / dt))
        for _ in range(n_calib):                       # standstill: estimate gyro bias
            est.add_calibration(sensors.measure(truth))
            sim.send(0.0, 0.0)
            truth = sim.read_truth()
        est.finish_calibration()

        s_est = s_true = 0.0
        u_prev = np.zeros(2)
        next_print = PROGRESS_EVERY
        step = 0
        while True:
            t = truth["t"] - t0
            meas = sensors.measure(truth)
            est.update(meas)
            y, u_v, u_w = est.model_pairs()
            model.update(y, u_v, u_w, dt)

            pose = est.pose()
            s_est, cte_est, _ = path.closest_point(pose[:2], s_hint=s_est)
            s_true, cte_true, _ = path.closest_point((truth["x"], truth["y"]), s_hint=s_true)
            done = s_est >= path.length - 0.05 or t > t_max

            ref_poses, ref_twists = path.ref_window(s_est, N, dt, v_ref)
            A, b = model.params()
            if done:
                u, stats = np.zeros(2), {"solve_ms": 0.0, "solve_ok": 1}
            else:
                u, _, stats = mpc.solve(pose, ref_poses, ref_twists, A, b, u_prev)

            row = {"step": step, "t": t, "lap": int(path.lap_index(s_true)),
                   "x": truth["x"], "y": truth["y"], "yaw": truth["yaw"], "z": truth["z"],
                   "v_fwd": truth["v_fwd"], "v_lat": truth["v_lat"], "yaw_rate": truth["gyro_z"]}
            for i in range(4):
                row[f"w{i}_speed"] = truth[f"w{i}_speed"]
            for i in range(4):
                row[f"w{i}_torque"] = truth[f"w{i}_torque"]
            for i in range(4):
                row[f"w{i}_sinkage"] = truth[f"w{i}_sinkage"]
            for i in range(4):
                row[f"w{i}_kphi"] = truth[f"w{i}_kphi"]
            row.update({"enc_L": meas["enc_L"], "enc_R": meas["enc_R"], "gyro": meas["gyro"],
                        "vo_fwd": meas["vo_fwd"], "vo_lat": meas["vo_lat"]})
            for i in range(4):
                row[f"torque_meas{i}"] = meas["torque"][i]
            row.update({"x_est": pose[0], "y_est": pose[1], "yaw_est": pose[2],
                        "y_v": y[0], "y_w": y[1], "phi_v_L": u_v[0], "phi_v_R": u_v[1],
                        "phi_w_L": u_w[0], "phi_w_R": u_w[1],
                        "s_est": s_est, "s_true": s_true, "cte_true": cte_true, "cte_est": cte_est,
                        "est_err": math.hypot(pose[0] - truth["x"], pose[1] - truth["y"]),
                        "ref_x": ref_poses[0, 0], "ref_y": ref_poses[1, 0], "ref_yaw": ref_poses[2, 0]})
            row.update(model.state())
            row.update({"cmd_L": u[0], "cmd_R": u[1], **stats})
            log.write(row)

            if not quiet and t >= next_print:
                next_print += PROGRESS_EVERY
                print(f"{tag} t={t:6.1f}s lap {int(path.lap_index(s_true)) + 1}/{path.laps} "
                      f"progress {s_true:5.1f}/{path.length:.1f} m  cte={100 * cte_true:+6.1f} cm  "
                      f"est_err={100 * row['est_err']:5.1f} cm  solve={stats['solve_ms']:5.1f} ms  "
                      f"wall={time.time() - wall0:6.0f}s", flush=True)
            if done:
                break
            sim.send(float(u[0]), float(u[1]))
            u_prev = u
            truth = sim.read_truth()
            step += 1

    log.close()
    m = metrics_mod.compute(out_dir)
    m["wall_time_s"] = time.time() - wall0
    m["completed"] = bool(s_est >= path.length - 0.05)
    save_json(m, out_dir / "metrics.json")
    if not quiet:
        print(f"{tag} done: rms cte {100 * m['rms_cte']:.1f} cm, max {100 * m['max_cte']:.1f} cm, "
              f"final {100 * m['final_pos_err']:.1f} cm, wall {m['wall_time_s'] / 60:.1f} min", flush=True)
    return m


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("experiment", help="experiment yaml")
    ap.add_argument("--baseline", required=True, choices=["B0", "B1", "B2a", "B2b"])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--noise-scale", type=float)
    ap.add_argument("--max-sim-time", type=float, help="stop after this many s of sim time (smoke test)")
    ap.add_argument("--out-dir", type=Path, help="default: results/baselines/<experiment>/trials/<baseline>__s<seed>")
    args = ap.parse_args()
    run_trial(load_yaml(args.experiment), args.baseline, args.seed, args.noise_scale,
              out_dir=args.out_dir, max_sim_time=args.max_sim_time)


if __name__ == "__main__":
    main()
