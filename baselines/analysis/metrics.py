"""Per-trial metrics computed from control_log.csv (all errors against ground truth)."""

import math

import numpy as np

from baselines.common import load_yaml, read_csv
from baselines.paths.reference import path_from_config
from baselines.terrain.maps import load_map


def rms(x):
    x = np.asarray(x, float)
    return float(np.sqrt(np.mean(x ** 2))) if len(x) else float("nan")


def compute(trial_dir):
    log = read_csv(trial_dir / "control_log.csv")
    cfg = load_yaml(trial_dir / "config.yaml")
    cte = log["cte_true"]
    laps = log["lap"].astype(int)
    du = np.hypot(np.diff(log["cmd_L"]), np.diff(log["cmd_R"])) if len(cte) > 1 else np.zeros(1)

    # final position error: true end pose vs path end point
    path = path_from_config(cfg["experiment"]["path"], load_map(cfg["experiment"]["map"]))
    ex, ey, _, _ = path.sample(path.length)
    final_err = math.hypot(log["x"][-1] - ex, log["y"][-1] - ey)

    out = {
        "rms_cte": rms(cte),
        "max_cte": float(np.max(np.abs(cte))),
        "mean_abs_cte": float(np.mean(np.abs(cte))),
        "final_pos_err": final_err,
        "final_est_err": float(log["est_err"][-1]),
        "max_est_err": float(np.max(log["est_err"])),
        "mean_wheel_speed_change": float(np.mean(du)),
        "mean_solve_ms": float(np.mean(log["solve_ms"])),
        "max_solve_ms": float(np.max(log["solve_ms"])),
        "solve_failures": int(np.sum(log["solve_ok"] == 0)),
        "sim_time_s": float(log["t"][-1]),
        "progress_m": float(log["s_true"][-1]),
        "path_length_m": float(path.length),
    }
    for lap in range(int(cfg["experiment"]["path"].get("laps", 1))):
        out[f"rms_cte_lap{lap + 1}"] = rms(cte[laps == lap])
    return out
