#!/usr/bin/env python3
"""
Is there terrain information in the data for KNODE to learn?

Three checks on the exp6 train / val runs (run after collecting, before training):

  1. Steady driving binned by the firmness level under the wheels:
     achieved/commanded speed, sinkage, torque.  -> does terrain change motion?
  2. Left/right asymmetry: correlation between the right-minus-left firmness
     difference and the yaw-rate error of f_known.  -> does uneven terrain turn
     the rover (the Exp3-Exp5 mechanism)?
  3. Linear predictability of f_known's twist error 0.5 s ahead (R^2 on the
     validation map) from: commands only / + proprioceptive features / +
     true terrain under the wheels.  A crude lower bound on what KNODE can
     learn, and how much of it is terrain-related.

Usage:  python3 -m knode.terrain_signal  [--train-map NAME --val-map NAME]
"""

import argparse

import numpy as np

from knode import data
from knode.known_model import load_params, rollout


def levels(run):
    """(N, 4) firmness level under each wheel (0 loose .. 1 packed)."""
    if "level_w0" in run.cols:
        return np.stack([run.cols[f"level_w{i}"] for i in range(4)], axis=1)
    return np.stack([data.kphi_to_level(run.cols[f"kphi_w{i}"]) for i in range(4)], axis=1)


def steady_mask(run, hold_s=0.5):
    du = np.abs(np.diff(run.u, axis=0, prepend=run.u[:1])).sum(1) > 1e-6
    k = int(round(hold_s / run.dt))
    return (run.t > 3) & (np.convolve(du, np.ones(k), "same") == 0)


def check_motion(runs, k_w):
    L, RV, SK, TQ, ASY = [], [], [], [], []
    for r in runs:
        lv = levels(r)
        m = steady_mask(r) & (r.u[:, 0] > 0.15)
        L.append(lv[m].mean(1)); RV.append(r.s[m, 0] / r.u[m, 0])
        SK.append(np.mean([r.cols[f"w{i}_sinkage"] for i in range(4)], axis=0)[m])
        TQ.append(np.mean(np.abs([r.cols[f"w{i}_torque"] for i in range(4)]), axis=0)[m])
        d_lr = (lv[:, 1] + lv[:, 3]) / 2 - (lv[:, 0] + lv[:, 2]) / 2   # right - left
        ASY.append(np.c_[d_lr[m], r.s[m, 2] - k_w * r.u[m, 1]])
    L, RV, SK, TQ = map(np.concatenate, (L, RV, SK, TQ)); ASY = np.concatenate(ASY)

    print(f"\n1. steady driving (cmd_v > 0.15, command held 0.5 s): {len(L)} samples")
    print(f"   {'level under wheels':>20s} {'n':>6s} {'v/cmd':>7s} {'sinkage':>9s} {'|torque|':>9s}")
    edges = np.quantile(L, np.linspace(0, 1, 6))
    for a, b in zip(edges[:-1], edges[1:]):
        m = (L >= a) & (L <= b)
        print(f"   {a:8.2f} - {b:5.2f}      {m.sum():6d} {np.median(RV[m]):7.3f} "
              f"{np.median(SK[m]) * 100:7.2f}cm {np.median(TQ[m]):9.2f}")

    big = np.abs(ASY[:, 0]) > 0.3
    print(f"\n2. left/right asymmetry: |right-left level| > 0.3 in {100 * big.mean():.0f}% of samples")
    print(f"   corr(right-left level, yaw-rate error of k_w*cmd) = "
          f"{np.corrcoef(ASY[:, 0], ASY[:, 1])[0, 1]:+.3f} (all), "
          f"{np.corrcoef(ASY[big, 0], ASY[big, 1])[0, 1] if big.sum() > 10 else float('nan'):+.3f} (asymmetric only)")


def check_predictability(train, val, prm, horizon=0.5):
    def build(runs, which):
        X, Y = [], []
        for r in runs:
            w = data.windows(r, horizon, 0.1, feature_set="proprio")
            if w is None:
                continue
            S, _ = rollout(w["s"][:, 0], w["pose"][:, 0], w["u"], r.dt, prm)
            k0 = np.searchsorted(r.t, w["t0"])
            lv = levels(r)[k0]
            lr = ((lv[:, 1] + lv[:, 3]) - (lv[:, 0] + lv[:, 2]))[:, None] / 2
            u0 = w["u"][:, 0]
            base = np.c_[w["s"][:, 0], u0]

            def inter(f):   # f and f x each command: terrain scales the response to u
                return np.c_[f, (f[:, :, None] * u0[:, None, :]).reshape(len(f), -1)]
            z0 = w["z"][:, 0]
            terr = np.c_[lv, lr]
            feats = {"commands": base,
                     "+ proprioception": np.c_[base, inter(z0)],
                     "+ true terrain": np.c_[base, inter(terr)],
                     "+ both": np.c_[base, inter(z0), inter(terr)]}[which]
            X.append(feats); Y.append(w["s"][:, -1] - S[:, -1])
        return np.concatenate(X), np.concatenate(Y)

    print(f"\n3. linear R^2 (features + feature x command terms) of f_known's twist error {horizon} s ahead, fitted on train, "
          f"scored on the VALIDATION map:")
    print(f"   {'features':18s} {'v_fwd':>7s} {'v_lat':>7s} {'yaw':>7s}")
    for which in ("commands", "+ proprioception", "+ true terrain", "+ both"):
        Xt, Yt = build(train, which); Xv, Yv = build(val, which)
        mu, sd = Xt.mean(0), Xt.std(0) + 1e-9
        A = np.c_[(Xt - mu) / sd, np.ones(len(Xt))]; Av = np.c_[(Xv - mu) / sd, np.ones(len(Xv))]
        W = np.linalg.solve(A.T @ A + 1e-3 * np.eye(A.shape[1]), A.T @ Yt)
        r2 = 1 - ((Av @ W - Yv) ** 2).sum(0) / ((Yv - Yv.mean(0)) ** 2).sum(0)
        print(f"   {which:18s} {r2[0]:+7.2f} {r2[1]:+7.2f} {r2[2]:+7.2f}")
    print(f"   (residual std on val: v_fwd {Yv[:, 0].std():.4f} m/s, v_lat {Yv[:, 1].std():.4f} m/s, "
          f"yaw {Yv[:, 2].std():.4f} rad/s)")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train-map", default=data.TRAIN_MAP)
    ap.add_argument("--val-map", default=data.VAL_MAP)
    ap.add_argument("--params", default="knode/f_known.json",
                    help="f_known parameters (run knode.baseline first)")
    args = ap.parse_args()
    data.SPLIT_PATTERNS["train"] = [f"exp6_{args.train_map}_seed*.csv"]
    data.SPLIT_PATTERNS["val"] = [f"exp6_{args.val_map}_seed*.csv"]

    train, val = data.load_split("train"), data.load_split("val")
    if not train or not val:
        raise SystemExit("need train and val runs; collect them with scripts/run_sweep.py")
    prm = load_params(args.params)
    print(f"f_known: {prm}")
    check_motion(train + val, prm.k_w)
    check_predictability(train, val, prm)


if __name__ == "__main__":
    main()
