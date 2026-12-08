"""Open-loop k-step prediction error of each twist model, replayed on logged data.

    python3 -m baselines.analysis.prediction_eval results/baselines/E2_circle_offcenter/trials/B0__s42

For each model, replay the log step by step (online models update exactly as
they would have), and every few steps roll the model forward k steps from the
TRUE pose using the logged measured wheel speeds; compare with the true pose
k steps later. Isolates model quality from closed-loop feedback.
Writes prediction_eval.csv and prediction_eval.png into the trial directory.
"""

import argparse
import csv
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from baselines.common import BASELINE_COLORS, load_yaml, read_csv
from baselines.models import make_model

KS = (1, 5, 10, 15)
EVERY = 5


def rollout(x0, us, A, b, dt):
    x, y, yaw = x0
    for u in us:
        v, w = A @ u + b
        ym = yaw + 0.5 * dt * w
        x += dt * v * math.cos(ym)
        y += dt * v * math.sin(ym)
        yaw += dt * w
    return x, y


def evaluate(trial_dir, baselines=("B0", "B1", "B2a", "B2b")):
    log = read_csv(Path(trial_dir) / "control_log.csv")
    cfg = load_yaml(Path(trial_dir) / "config.yaml")
    dt = cfg["mpc"]["dt"]
    models_cfg = load_yaml("baselines/configs/models.yaml")
    # wheel speeds actually achieved over each step: next step's encoder reading
    U = np.column_stack([log["enc_L"], log["enc_R"]])[1:]
    n = len(U)
    results = {}
    for name in baselines:
        try:
            model = make_model(name, models_cfg)
        except FileNotFoundError as e:
            print(f"skip {name}: {e}")
            continue
        errs = {k: [] for k in KS}
        for i in range(n):
            model.update((log["y_v"][i], log["y_w"][i]), (log["phi_v_L"][i], log["phi_v_R"][i]),
                         (log["phi_w_L"][i], log["phi_w_R"][i]), dt)
            if i % EVERY:
                continue
            A, b = model.params()
            x0 = (log["x"][i], log["y"][i], log["yaw"][i])
            for k in KS:
                if i + k <= n:
                    px, py = rollout(x0, U[i:i + k], A, b, dt)
                    errs[k].append(math.hypot(px - log["x"][i + k], py - log["y"][i + k]))
        results[name] = {k: float(np.sqrt(np.mean(np.square(v)))) for k, v in errs.items() if v}
    return results


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("trial_dir")
    args = ap.parse_args()
    res = evaluate(args.trial_dir)
    out = Path(args.trial_dir)
    with open(out / "prediction_eval.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["baseline"] + [f"rmse_k{k}_m" for k in KS])
        for b, r in res.items():
            w.writerow([b] + [f"{r.get(k, float('nan')):.4f}" for k in KS])
    fig, ax = plt.subplots(figsize=(6, 4))
    for b, r in res.items():
        ks = sorted(r)
        ax.plot([k * 0.1 for k in ks], [100 * r[k] for k in ks], "o-", color=BASELINE_COLORS.get(b), label=b)
    ax.set(xlabel="prediction horizon (s)", ylabel="RMS position error (cm)", title="open-loop prediction error")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "prediction_eval.png", dpi=150)
    for b, r in res.items():
        print(b, {f"{k * 0.1:.1f}s": f"{100 * v:.2f} cm" for k, v in r.items()})


if __name__ == "__main__":
    main()
