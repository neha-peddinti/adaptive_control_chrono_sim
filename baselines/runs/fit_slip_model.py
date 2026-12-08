"""Fit the B2a slip model from excitation logs.

    python3 -m baselines.runs.fit_slip_model

Reads results/baselines/excitation/*/control_log.csv, low-pass filters the
measured twist and wheel speeds, fits A by bounded least squares, and writes
results/baselines/fits/slip_ls_uniform/{theta.json, fit.png}.
"""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import butter, filtfilt

from baselines.common import RESULTS_ROOT, read_csv, save_json
from baselines.models.base import nominal_A
from baselines.models.slip_ls import fit

CUTOFF_HZ = 1.0          # low-pass cutoff for measured signals
MIN_WHEEL_SPEED = 0.1    # rad/s; drop near-standstill samples
SKIP_START_S = 2.0       # drop the start-up transient of each run


def lowpass(x, dt):
    b, a = butter(2, CUTOFF_HZ * 2 * dt)
    return filtfilt(b, a, x) if len(x) > 15 else x


def load_dataset(excitation_dir):
    parts = {k: [] for k in ("phi_v", "y_v", "phi_w", "y_w")}
    runs = sorted(excitation_dir.glob("*/control_log.csv"))
    if not runs:
        raise FileNotFoundError(f"no excitation logs in {excitation_dir}; run collect_excitation first")
    for f in runs:
        log = read_csv(f)
        dt = float(np.median(np.diff(log["t"])))
        cols = {c: lowpass(log[c], dt) for c in ("y_v", "y_w", "phi_v_L", "phi_v_R", "phi_w_L", "phi_w_R")}
        keep = (log["t"] > SKIP_START_S) & (np.maximum(np.abs(log["phi_v_L"]), np.abs(log["phi_v_R"])) > MIN_WHEEL_SPEED)
        parts["phi_v"].append(np.column_stack([cols["phi_v_L"], cols["phi_v_R"]])[keep])
        parts["phi_w"].append(np.column_stack([cols["phi_w_L"], cols["phi_w_R"]])[keep])
        parts["y_v"].append(cols["y_v"][keep])
        parts["y_w"].append(cols["y_w"][keep])
    return {k: np.concatenate(v) for k, v in parts.items()}, [str(r.parent.name) for r in runs]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--excitation-dir", default=str(RESULTS_ROOT / "excitation"))
    ap.add_argument("--out", default=str(RESULTS_ROOT / "fits" / "slip_ls_uniform"))
    args = ap.parse_args()

    data, runs = load_dataset(Path(args.excitation_dir))
    A, diag = fit(data["phi_v"], data["y_v"], data["phi_w"], data["y_w"])
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    save_json({"A": A.tolist(), "A_nominal": nominal_A().tolist(), "runs": runs,
               "cutoff_hz": CUTOFF_HZ, **diag}, out / "theta.json")

    nom = nominal_A()
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, row, phi, y, label in ((axes[0], 0, data["phi_v"], data["y_v"], "v (m/s)"),
                                   (axes[1], 1, data["phi_w"], data["y_w"], "omega (rad/s)")):
        ax.scatter(y, phi @ nom[row], s=3, alpha=0.4, color="#6b6b6b", label="nominal (no slip)")
        ax.scatter(y, phi @ A[row], s=3, alpha=0.4, color="#ff7f0e", label="fitted slip model")
        lim = [min(y.min(), 0), y.max() * 1.1]
        ax.plot(lim, lim, "k--", lw=1)
        ax.set(xlabel=f"measured {label}", ylabel=f"predicted {label}", title=label.split()[0])
        ax.legend(markerscale=4, fontsize=8)
    fig.suptitle(f"B2a fit: slip L={diag['slip_left']:.2f}, R={diag['slip_right']:.2f}, "
                 f"effective track {diag['effective_track_width']:.2f} m")
    fig.tight_layout()
    fig.savefig(out / "fit.png", dpi=150)
    print(f"A =\n{A}\nnominal =\n{nom}")
    for k, v in diag.items():
        print(f"  {k}: {v:.4g}" if isinstance(v, float) else f"  {k}: {v}")
    print(f"Saved {out / 'theta.json'} and {out / 'fit.png'}")


if __name__ == "__main__":
    main()
