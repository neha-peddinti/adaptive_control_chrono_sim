"""Collect excitation data for fitting the B2a slip model.

Excitation = deliberately varied drive commands (random speed and turn-rate steps)
so that the least-squares fit sees many wheel-speed combinations. Runs on
uniform-stiffness soil only, so B2a never sees the band map it is tested on.

    python3 -m baselines.runs.collect_excitation --kphi 1.0e6 2.75e6 4.5e6 --duration 60

Writes results/baselines/excitation/kphi<value>__s<seed>/control_log.csv (same
measurement columns as experiment trials).
"""

import argparse
import math
import time

import numpy as np

from baselines.common import RESULTS_ROOT, CsvLogger, load_yaml, resolve
from baselines.models.base import twist_to_wheel
from baselines.sensing.estimator import Estimator
from baselines.sensing.sensors import Sensors
from baselines.sim_interface.bridge import SimProcess

V_RANGE = (0.1, 0.3)        # m/s
W_RANGE = (-0.25, 0.25)     # rad/s
HOLD_RANGE = (2.0, 4.0)     # s each command is held
RETURN_RADIUS = 4.0         # m; beyond this, steer back toward the origin


def excitation_schedule(rng, duration):
    """Piecewise-constant (v, omega) commands: list of (t_end, v, w)."""
    t, out = 0.0, []
    while t < duration:
        t += rng.uniform(*HOLD_RANGE)
        out.append((t, rng.uniform(*V_RANGE), rng.uniform(*W_RANGE)))
    return out


def collect(kphi, seed, duration, map_csv, noise_scale=1.0):
    sensors_cfg = load_yaml("baselines/configs/sensors.yaml")
    dt = load_yaml("baselines/configs/mpc.yaml")["dt"]
    out_dir = RESULTS_ROOT / "excitation" / f"kphi{kphi:.3g}__s{seed}"
    rng = np.random.default_rng(seed)
    schedule = excitation_schedule(rng, duration)
    sensors = Sensors(sensors_cfg, noise_scale, seed, dt)
    start = (0.0, 0.0, 0.0)
    est = Estimator(start, dt, sensors_cfg["visual_odometry"]["latency_steps"])
    out_dir.mkdir(parents=True, exist_ok=True)
    log = CsvLogger(out_dir / "control_log.csv")
    wall0 = time.time()
    with SimProcess(resolve(map_csv), start, out_dir, dt, uniform_kphi=kphi) as sim:
        truth = sim.read_truth()
        t0 = truth["t"]
        for _ in range(int(round(sensors_cfg["estimator"]["calibration_time"] / dt))):
            est.add_calibration(sensors.measure(truth))
            sim.send(0.0, 0.0)
            truth = sim.read_truth()
        est.finish_calibration()
        k, step = 0, 0
        while True:
            t = truth["t"] - t0
            if t >= duration:
                break
            meas = sensors.measure(truth)
            est.update(meas)
            y, u_v, u_w = est.model_pairs()
            while k < len(schedule) - 1 and t >= schedule[k][0]:
                k += 1
            v, w = schedule[k][1], schedule[k][2]
            x_e, y_e, yaw_e = est.pose()
            if math.hypot(x_e, y_e) > RETURN_RADIUS:     # keep the rover on the terrain patch
                bearing = math.atan2(-y_e, -x_e)
                w = float(np.clip(1.0 * math.remainder(bearing - yaw_e, 2 * math.pi), *W_RANGE))
            u = twist_to_wheel((v, w))
            log.write({"step": step, "t": t, "x": truth["x"], "y": truth["y"], "yaw": truth["yaw"],
                       "v_fwd": truth["v_fwd"], "yaw_rate": truth["gyro_z"],
                       "enc_L": meas["enc_L"], "enc_R": meas["enc_R"], "gyro": meas["gyro"],
                       "vo_fwd": meas["vo_fwd"], "vo_lat": meas["vo_lat"],
                       "y_v": y[0], "y_w": y[1], "phi_v_L": u_v[0], "phi_v_R": u_v[1],
                       "phi_w_L": u_w[0], "phi_w_R": u_w[1],
                       "cmd_v": v, "cmd_w": w, "cmd_L": u[0], "cmd_R": u[1], "kphi": kphi})
            sim.send(float(u[0]), float(u[1]))
            truth = sim.read_truth()
            step += 1
            if step % 100 == 0:
                print(f"[excitation kphi={kphi:.3g}] t={t:5.1f}/{duration:.0f}s  wall={time.time() - wall0:5.0f}s",
                      flush=True)
    log.close()
    return out_dir


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--kphi", nargs="+", type=float, default=[1.0e6, 2.75e6, 4.5e6])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--duration", type=float, default=60.0, help="s of excitation per soil")
    ap.add_argument("--map", default="scripts/maps/band_map_seed_42.csv",
                    help="only used for the sim's per-wheel Kphi log column")
    args = ap.parse_args()
    for kphi in args.kphi:
        print(f"Collecting excitation on uniform Kphi={kphi:.3g}", flush=True)
        print(f"  -> {collect(kphi, args.seed, args.duration, args.map)}", flush=True)


if __name__ == "__main__":
    main()
