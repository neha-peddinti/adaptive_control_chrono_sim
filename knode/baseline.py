#!/usr/bin/env python3
"""
Milestone 4: fit the known model f_known and measure how far it drifts.

  1. Fit tau and steady-state gain k (v and omega).  Default: on all training
     runs, so f_known is the average-terrain model and KNODE learns how the
     local terrain deviates from it.  --fit-on stiff uses uniform stiff runs
     instead (rigid-terrain reference).  Saved to knode/f_known.json.
  2. Roll f_known out open-loop on every run, from many start points, and
     measure pose / twist error vs prediction horizon.  This is the gap
     KNODE has to close; if it is small, there is little to learn.

Usage (from the package root):
    python3 -m knode.baseline                 # fit + evaluate everything
    python3 -m knode.baseline --fit-on stiff --stiff-kphi 30000

Outputs:
    knode/f_known.json
    data_collection/plots/knode/baseline_tau_fit.png
    data_collection/plots/knode/baseline_drift_vs_horizon.png
    data_collection/plots/knode/baseline_example_rollouts.png
    data_collection/plots/knode/baseline_drift.csv
"""

import argparse
import os
from collections import defaultdict

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from knode import data
from knode.known_model import KnownParams, fit_known, rollout, save_params

HERE = os.path.dirname(os.path.abspath(__file__))
PLOTS_DIR = os.path.join(os.path.abspath(data.PKG_DIR), "data_collection", "plots", "knode")
HORIZONS = [0.5, 1.0, 2.0, 3.0, 5.0]   # s


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def stiff_runs(runs, kphi_min):
    """Runs on uniform terrain at or above kphi_min (exp0, exp5 uniform)."""
    out = []
    for r in runs:
        uniform = ("kphi_low" not in r.cols) or (r.cols["kphi_low"][0] == r.cols["kphi_high"][0])
        if r.group in ("exp0", "exp5") and uniform and r.kphi >= kphi_min:
            out.append(r)
    return out


def drift(run, prm, horizon_s, stride_s=1.0):
    """Open-loop f_known errors at each horizon, over all windows of a run."""
    w = data.windows(run, horizon_s, stride_s)
    if w is None:
        return None
    dt = run.dt
    S, P = rollout(w["s"][:, 0], w["pose"][:, 0], w["u"], dt, prm)
    res = {}
    for H in HORIZONS:
        k = int(round(H / dt))
        if k >= S.shape[1]:
            continue
        pos_err = np.hypot(P[:, k, 0] - w["pose"][:, k, 0], P[:, k, 1] - w["pose"][:, k, 1])
        hdg_err = np.abs(wrap(P[:, k, 2] - w["pose"][:, k, 2]))
        v_err = np.abs(S[:, k, 0] - w["s"][:, k, 0])
        w_err = np.abs(S[:, k, 2] - w["s"][:, k, 2])
        res[H] = {"pos": pos_err, "hdg": hdg_err, "v": v_err, "w": w_err}
    return res


def kphi_label(run):
    if "map" in run.cols:
        return str(run.cols["map"][0])
    if "kphi_low" in run.cols and run.cols["kphi_low"][0] != run.cols["kphi_high"][0]:
        return f"bands {run.cols['kphi_high'][0]:.0f}/{run.cols['kphi_low'][0]:.0f}"
    return f"{run.kphi:.0f}" if np.isfinite(run.kphi) else "?"


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fit-on", choices=["train", "stiff"], default="train",
                    help="fit f_known on all training runs (default: f_known becomes the "
                         "average-terrain model) or only on uniform stiff runs (exp0/exp5)")
    ap.add_argument("--stiff-kphi", type=float, default=30000,
                    help="with --fit-on stiff: min Kphi of runs used (default 30000)")
    ap.add_argument("--fit-window", type=float, default=3.0, help="tau-fit window length (s)")
    ap.add_argument("--horizon", type=float, default=max(HORIZONS), help="longest horizon (s)")
    ap.add_argument("--no-gain", action="store_true",
                    help="fix k_v = k_w = 1 (ideal diff drive) instead of fitting them")
    args = ap.parse_args()
    os.makedirs(PLOTS_DIR, exist_ok=True)

    train = data.load_split("train")
    val = data.load_split("val")
    test = data.load_split("test")
    exp0 = data.load_glob("exp0_*.csv")
    print(f"exp0: {len(exp0)} runs")

    # ---------------------------------------------------------------- 1. tau
    if args.fit_on == "stiff":
        fit_runs = stiff_runs(data.load_glob("exp5_*.csv") + exp0, args.stiff_kphi)
    else:
        fit_runs = train
    if not fit_runs:
        raise SystemExit("No runs to fit f_known on. Collect data first: "
                         "python3 scripts/run_sweep.py --only exp6train exp6val")
    dt = fit_runs[0].dt
    wins = [w for r in fit_runs
            if (w := data.windows(r, args.fit_window, 0.5)) is not None]
    prm, curves = fit_known(wins, dt, fit_gain=not args.no_gain)
    print(f"\nfitted on {len(fit_runs)} {args.fit_on} runs ({sum(len(w['s']) for w in wins)} windows):"
          f"  {prm}")
    if not args.no_gain:
        print(f"  k_w = {prm.k_w:.3f}  ->  effective track width ~ "
              f"{data.TRACK_WIDTH / max(prm.k_w, 1e-6):.2f} m (geometric {data.TRACK_WIDTH} m)")
    if args.fit_on == "stiff" and not any(r.group == "exp5" for r in fit_runs):
        print("  note: no exp5 runs in the fit; exp0 has no turning, so tau_w is "
              "poorly determined until exp5 is collected")

    # steady-state diagnostic: how much of the command is actually achieved
    for r in fit_runs:
        moving = np.abs(r.u[:, 0]) > 0.05
        if moving.any():
            ratio = np.median(r.s[moving, 0] / r.u[moving, 0])
            print(f"  {r.name:45s} median v_fwd / cmd_v = {ratio:.3f}")

    save_params(os.path.join(HERE, "f_known.json"), prm,
                {"fit_runs": [r.name for r in fit_runs], "fit_on": args.fit_on,
                 "dt": dt})

    fig, ax = plt.subplots(1, 2, figsize=(10, 3.5))
    for a, key, tau, k, lbl in [(ax[0], "rmse_v", prm.tau_v, prm.k_v, "v_fwd (m/s)"),
                                (ax[1], "rmse_w", prm.tau_w, prm.k_w, "yaw rate (rad/s)")]:
        a.semilogx(curves["taus"], curves[key])
        a.axvline(tau, color="crimson", ls="--", label=f"tau = {tau:.3f} s, k = {k:.3f}")
        a.set_xlabel("tau (s)"); a.set_ylabel(f"rollout RMSE, {lbl}")
        a.grid(True, alpha=0.3); a.legend()
    fig.suptitle(f"f_known: output-error fit of lag + gain (fit on: {args.fit_on})")
    fig.tight_layout(); fig.savefig(os.path.join(PLOTS_DIR, "baseline_tau_fit.png"), dpi=120)

    # -------------------------------------------------------------- 2. drift
    rows = []
    by_cell = defaultdict(lambda: defaultdict(list))   # (split, label) -> H -> pos errs
    for split, runs in [("train", train), ("val", val), ("test", test), ("exp0", exp0)]:
        for r in runs:
            d = drift(r, prm, args.horizon)
            if d is None:
                continue
            label = f"{r.group} kphi={kphi_label(r)}"
            for H, e in d.items():
                by_cell[(split, label)][H].append(e["pos"])
                rows.append((split, r.name, r.group, kphi_label(r), H,
                             np.median(e["pos"]), np.percentile(e["pos"], 90),
                             np.degrees(np.median(e["hdg"])),
                             np.median(e["v"]), np.median(e["w"])))

    csv_path = os.path.join(PLOTS_DIR, "baseline_drift.csv")
    with open(csv_path, "w") as f:
        f.write("split,run,group,kphi,horizon_s,pos_err_median_m,pos_err_p90_m,"
                "heading_err_median_deg,v_err_median,w_err_median\n")
        for row in rows:
            f.write(",".join(str(x) if isinstance(x, str) else f"{x:.6g}" for x in row) + "\n")

    print(f"\nf_known position error (median over windows) vs horizon:")
    print(f"  {'split':6s} {'runs':36s} " + " ".join(f"{h:>6.1f}s" for h in HORIZONS))
    for (split, label), per_h in sorted(by_cell.items()):
        meds = [np.median(np.concatenate(per_h[h])) if h in per_h else np.nan for h in HORIZONS]
        print(f"  {split:6s} {label:36s} " + " ".join(f"{m:6.3f}m" for m in meds))

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
    for a, splits, title in [(axes[0], ("train", "val", "exp0"), "training / validation runs"),
                             (axes[1], ("test",), "held-out test runs (exp3, exp4)")]:
        for (split, label), per_h in sorted(by_cell.items()):
            if split not in splits:
                continue
            hs = [h for h in HORIZONS if h in per_h]
            a.plot(hs, [np.median(np.concatenate(per_h[h])) for h in hs], "o-",
                   label=f"{label} ({split})", ms=3)
        a.set_title(title); a.set_xlabel("prediction horizon (s)")
        a.grid(True, alpha=0.3); a.legend(fontsize=6, ncol=1)
    axes[0].set_ylabel("median position error of f_known (m)")
    fig.suptitle(f"Open-loop drift of f_known  ({prm})")
    fig.tight_layout()
    fig.savefig(os.path.join(PLOTS_DIR, "baseline_drift_vs_horizon.png"), dpi=120)

    # ------------------------------------------------- 3. example rollouts
    examples = (sorted(train, key=lambda r: r.kphi)[:2] + test[:2])[:4]
    if examples:
        fig, axes = plt.subplots(1, len(examples), figsize=(4.5 * len(examples), 4.2))
        axes = np.atleast_1d(axes)
        for a, r in zip(axes, examples):
            seg = data.windows(r, min(20.0, r.t[-1] - 1.5), 1e9)
            if seg is None:
                continue
            S, P = rollout(seg["s"][:, 0], seg["pose"][:, 0], seg["u"], r.dt, prm)
            a.plot(seg["pose"][0, :, 0], seg["pose"][0, :, 1], "k-", label="logged")
            a.plot(P[0, :, 0], P[0, :, 1], "--", color="crimson", label="f_known open loop")
            a.plot(*seg["pose"][0, 0, :2], "go")
            a.set_aspect("equal"); a.grid(True, alpha=0.3)
            a.set_title(f"{r.name}\n(first 20 s)", fontsize=8); a.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(os.path.join(PLOTS_DIR, "baseline_example_rollouts.png"), dpi=120)

    print(f"\nwrote {os.path.join(HERE, 'f_known.json')}")
    print(f"wrote plots + {os.path.basename(csv_path)} to {PLOTS_DIR}")


if __name__ == "__main__":
    main()
