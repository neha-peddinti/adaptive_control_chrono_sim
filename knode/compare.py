#!/usr/bin/env python3
"""
Compare trained KNODE variants on the SAME validation windows.

For every model in knode/models/*/ (one per --features x --seed), this
re-runs the 2 s open-loop predictions on the validation map and records,
per window: position error at each horizon and the twist loss over the
window (same normalisation as training).  Then:

  1. Table: median position error at 0.5 / 1 / 2 s and twist RMSE per
     channel, for f_known and each feature set (mean over seeds, +- the
     seed spread when there are several seeds).
  2. Paired differences between feature sets with 90% confidence
     intervals from a bootstrap over validation RUNS (windows from one run
     overlap and are correlated, so resampling windows would overstate
     certainty).  Includes the headline number:
         gap closed = (none - proprio) / (none - terrain)
     i.e. how much of the benefit of knowing the true terrain the rover
     recovers from proprioception alone.
  3. Breakdown by terrain at the window start (mean firmness, and the
     right-left firmness difference): where does each variant help?

Writes data_collection/plots/knode/compare.png and compare_windows.csv.

Usage:  ~/knode-venv/bin/python -m knode.compare  [--models none_seed0 proprio_seed0 ...]
"""

import argparse
import glob
import json
import os
from collections import defaultdict

import numpy as np
import torch

from knode import data
from knode.known_model import KnownParams
from knode.train import (CONTEXT_SETS, EVAL_HORIZONS, MODELS_DIR, Residual,
                         build_windows, predict)

ORDER = ["f_known", "none", "proprio", "terrain", "proprio+terrain"]
PLOT_DIR = os.path.join(os.path.abspath(data.PKG_DIR), "data_collection", "plots", "knode")


def load_model(d):
    spec = json.load(open(os.path.join(d, "model.json")))
    a = spec["args"]
    m = Residual(np.array(spec["input_mean"]), np.array(spec["input_std"]),
                 np.array(spec["out_scale"]), a["hidden"], a["layers"])
    m.load_state_dict(torch.load(os.path.join(d, "model.pt"), weights_only=True))
    m.eval()
    return spec, m


def per_window(W, S, P, dt, s_std):
    out = {"loss": (((S[:, 1:] - W["s"][:, 1:]) / s_std) ** 2).mean(axis=(1, 2))}
    for h in EVAL_HORIZONS:
        k = int(round(h / dt))
        out[f"pos_{h:g}s"] = np.linalg.norm(P[:, k, :2] - W["pose"][:, k, :2], axis=1)
    for j, c in enumerate(("v_fwd", "v_lat", "yaw")):
        out[f"sq_{c}"] = ((S[:, 1:, j] - W["s"][:, 1:, j]) ** 2).mean(1)
    return out


def summarise(e):
    r = {f"pos_{h:g}s": np.median(e[f"pos_{h:g}s"]) for h in EVAL_HORIZONS}
    r.update({f"rmse_{c}": np.sqrt(np.mean(e[f"sq_{c}"])) for c in ("v_fwd", "v_lat", "yaw")})
    r["loss"] = np.mean(e["loss"])
    return r


def bootstrap_runs(runs, stat, n=2000, seed=0):
    """stat(idx) over windows; resample whole runs. Returns (point, lo, hi) for a 90% CI."""
    rng = np.random.default_rng(seed)
    uniq = np.unique(runs)
    by_run = {r: np.flatnonzero(runs == r) for r in uniq}
    point = stat(np.arange(len(runs)))
    vals = []
    for _ in range(n):
        pick = rng.choice(uniq, len(uniq))
        vals.append(stat(np.concatenate([by_run[r] for r in pick])))
    lo, hi = np.nanpercentile(vals, [5, 95])
    return point, lo, hi


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="*", default=None,
                    help="model folder names in knode/models (default: all)")
    ap.add_argument("--metric", default="loss",
                    help="per-window metric for the paired comparison: loss, pos_1s, pos_2s ...")
    args = ap.parse_args()

    dirs = sorted(d for d in glob.glob(os.path.join(MODELS_DIR, "*"))
                  if os.path.exists(os.path.join(d, "model.pt")))
    if args.models:
        dirs = [d for d in dirs if os.path.basename(d) in args.models]
    if not dirs:
        raise SystemExit(f"no trained models in {MODELS_DIR}")
    specs = {os.path.basename(d): load_model(d) for d in dirs}

    # All models must share f_known, maps, window settings, or the comparison is unfair.
    first = next(iter(specs.values()))[0]
    for name, (sp, _) in specs.items():
        for key in ("f_known", "val_map", "dt"):
            if sp[key] != first[key]:
                raise SystemExit(f"{name}: {key} differs from the other models")
        for key in ("window", "ctx"):
            if sp["args"][key] != first["args"][key]:
                raise SystemExit(f"{name}: --{key} differs from the other models")
    prm = KnownParams(**first["f_known"])
    a0 = first["args"]
    data.SPLIT_PATTERNS["val"] = [f"exp6_{first['val_map']}_seed*.csv"]
    data.SPLIT_PATTERNS["train"] = [f"exp6_{first['train_map']}_seed*.csv"]
    val_runs = data.load_split("val")
    train_runs = data.load_split("train", verbose=False)

    # Windows per feature set (identical windows; only the context differs).
    cache = {}

    def windows_for(feats_key):
        if feats_key not in cache:
            cache[feats_key] = build_windows(val_runs, CONTEXT_SETS[feats_key],
                                             a0["window"], 0.5, a0["ctx"])
        return cache[feats_key]

    Wterr = windows_for("terrain")
    dt, runs = Wterr["dt"], Wterr["run"]
    s_std = np.concatenate([r.s for r in train_runs]).std(0)   # ~ training normalisation
    lv = Wterr["c"]                                             # level under each wheel, mean over ctx
    firm = lv.mean(1)
    d_lr = (lv[:, 1] + lv[:, 3]) / 2 - (lv[:, 0] + lv[:, 2]) / 2

    # ---- per-window errors --------------------------------------------------
    errs = {}
    S, P = predict(None, prm, Wterr, dt)
    errs["f_known"] = [per_window(Wterr, S, P, dt, s_std)]
    groups = defaultdict(list)
    for name, (sp, m) in specs.items():
        feats_key = sp["args"]["features"]
        W = windows_for(feats_key)
        assert np.array_equal(W["run"], runs), "window sets differ between feature sets"
        S, P = predict(m, prm, W, dt)
        groups[feats_key].append(per_window(W, S, P, dt, s_std))
        print(f"  evaluated {name}")
    errs.update(groups)
    variants = [v for v in ORDER if v in errs] + [v for v in errs if v not in ORDER]

    # Average each per-window metric over seeds -> one error vector per variant.
    mean_err = {v: {k: np.mean([e[k] for e in errs[v]], axis=0) for k in errs[v][0]}
                for v in variants}

    # ---- 1. table ---------------------------------------------------------------
    keys = [f"pos_{h:g}s" for h in EVAL_HORIZONS] + ["rmse_v_fwd", "rmse_v_lat", "rmse_yaw", "loss"]
    print(f"\n1. validation map ({len(runs)} windows from {len(np.unique(runs))} runs)")
    print("   " + f"{'variant':16s} {'seeds':>5s}" + "".join(f"{k:>14s}" for k in keys))
    for v in variants:
        per_seed = [summarise(e) for e in errs[v]]
        cells = []
        for k in keys:
            vals = np.array([ps[k] for ps in per_seed])
            scale = 100 if k.startswith("pos") else 1
            txt = f"{vals.mean() * scale:.2f}" if scale == 100 else f"{vals.mean():.4f}"
            if len(vals) > 1:
                txt += f"±{vals.std() * scale:.2f}" if scale == 100 else f"±{vals.std():.4f}"
            cells.append(txt)
        print("   " + f"{v:16s} {len(per_seed):5d}" + "".join(f"{c:>14s}" for c in cells))
    print("   (pos_* = median position error in cm; rmse in m/s, rad/s; ± = std over seeds)")

    # ---- 2. paired comparisons -----------------------------------------------------
    met = args.metric
    print(f"\n2. paired differences in mean '{met}' (positive = second is better), "
          f"90% CI from resampling runs")
    pairs = [("f_known", "none"), ("none", "proprio"), ("none", "terrain"),
             ("proprio", "terrain"), ("terrain", "proprio+terrain")]
    for a, b in pairs:
        if a in mean_err and b in mean_err:
            ea, eb = mean_err[a][met], mean_err[b][met]
            p, lo, hi = bootstrap_runs(runs, lambda i: np.mean(ea[i] - eb[i]))
            rel = 100 * p / np.mean(ea)
            sig = "" if lo <= 0 <= hi else "  *"
            print(f"   {a:>8s} -> {b:16s} {p:+.4f}  [{lo:+.4f}, {hi:+.4f}]  ({rel:+.1f}%){sig}")
    if all(v in mean_err for v in ("none", "proprio", "terrain")):
        en, ep, et = (mean_err[v][met] for v in ("none", "proprio", "terrain"))
        p, lo, hi = bootstrap_runs(
            runs, lambda i: np.mean(en[i] - ep[i]) / max(np.mean(en[i] - et[i]), 1e-12))
        print(f"\n   gap closed by proprioception = (none - proprio) / (none - terrain) "
              f"= {100 * p:.0f}%  [{100 * lo:.0f}%, {100 * hi:.0f}%]")
    print("   * = CI excludes zero.  Only", len(np.unique(runs)),
          "validation runs: treat CIs as rough.")

    # ---- 3. breakdown by terrain -----------------------------------------------
    print(f"\n3. mean '{met}' by terrain at the window start")
    bins = {"loose (firmness < 0.33)": firm < 0.33,
            "mixed (0.33 - 0.67)": (firm >= 0.33) & (firm <= 0.67),
            "packed (> 0.67)": firm > 0.67,
            "left/right same (|R-L| < 0.15)": np.abs(d_lr) < 0.15,
            "left/right differ (|R-L| > 0.3)": np.abs(d_lr) > 0.3}
    print("   " + f"{'':32s} {'n':>5s}" + "".join(f"{v:>16s}" for v in variants))
    for lab, msk in bins.items():
        print("   " + f"{lab:32s} {msk.sum():5d}" +
              "".join(f"{mean_err[v][met][msk].mean():16.4f}" for v in variants))

    # ---- outputs ------------------------------------------------------------------
    os.makedirs(PLOT_DIR, exist_ok=True)
    cols = {"run": runs, "firmness": firm, "right_minus_left": d_lr}
    for v in variants:
        for k, arr in mean_err[v].items():
            cols[f"{v}:{k}"] = arr
    with open(os.path.join(PLOT_DIR, "compare_windows.csv"), "w") as f:
        f.write(",".join(cols) + "\n")
        for i in range(len(runs)):
            f.write(",".join(str(cols[c][i]) for c in cols) + "\n")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.3))
    hs = [f"pos_{h:g}s" for h in EVAL_HORIZONS]
    width = 0.8 / len(variants)
    for i, v in enumerate(variants):
        ax[0].bar(np.arange(len(hs)) + i * width, [np.median(mean_err[v][h]) * 100 for h in hs],
                  width, label=v)
    ax[0].set_xticks(np.arange(len(hs)) + 0.4 - width / 2)
    ax[0].set_xticklabels([f"{h:g} s" for h in EVAL_HORIZONS])
    ax[0].set_ylabel("median position error (cm)"); ax[0].set_title("validation map")
    ax[0].legend(fontsize=8)
    for j, (x, lab, edges) in enumerate(((firm, "mean firmness under wheels",
                                          np.linspace(0, 1, 6)),
                                         (np.abs(d_lr), "|right - left firmness|",
                                          np.linspace(0, 1, 6)))):
        a = ax[j + 1]
        mid = (edges[:-1] + edges[1:]) / 2
        for v in variants:
            y = [mean_err[v][met][(x >= lo) & (x < hi)].mean() if ((x >= lo) & (x < hi)).sum() > 10
                 else np.nan for lo, hi in zip(edges[:-1], edges[1:])]
            a.plot(mid, y, "o-", label=v)
        a.set_xlabel(lab); a.set_ylabel(f"mean {met}")
    ax[1].set_title("error vs terrain firmness"); ax[2].set_title("error vs left/right difference")
    fig.tight_layout()
    out = os.path.join(PLOT_DIR, "compare.png")
    fig.savefig(out, dpi=120)
    print(f"\nwrote {out} and compare_windows.csv")


if __name__ == "__main__":
    main()
