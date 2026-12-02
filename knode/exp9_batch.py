#!/usr/bin/env python3
"""
Results of the exp9 batch (knode/exp9_batch_plan.csv, scripts/run_exp9_batch.sh):
original controller vs + f_known corrector vs + KNODE corrector, over several
placements of each shape on the validation map.  Scored from 3 s (settling).

Prints
  1. per shape: mean +- sd over placements of RMS tracking error (timed
     reference), mean cross-track error and max error, for each controller;
  2. KNODE vs f_known corrector, paired by placement: wins, mean difference
     with a 90% bootstrap CI over placements;
  3. every placement.
Writes (data_collection/plots/knode/)
  batch_<shape>_example.png   detail figure of the example placement (chosen in the plan)
  batch_summary.png           all placements on the map + paired per-placement errors
  batch_results.csv           one row per run

Usage:  ~/knode-venv/bin/python -m knode.exp9_batch
"""

import csv
import os

import numpy as np

from knode import data
from knode.compare import PLOT_DIR
from knode.mpc_figures import (C_AB, C_FK, C_KN, C_REF, EXPS, T_EVAL, box_for, metrics, plot_shape)
from knode.plan_exp9_batch import PLAN
from knode.shape_figures import TITLES, draw_map, load_map, style_axes

CTRL = EXPS["exp9"]
MODES = list(CTRL)          # base, fknown, knode


def load(mode, row):
    p = os.path.join(data.LOGS_DIR, f"exp9_{mode}_{row['shape']}_{data.VAL_MAP}_{row['run_id']}.csv")
    if not os.path.exists(p):
        return None
    r = data.load_run(p)
    pp = p[:-4] + "_pred.csv"
    r.pred = np.loadtxt(pp, delimiter=",", skiprows=1, ndmin=2) if os.path.exists(pp) else None
    return r


def boot_ci(d, n=4000, seed=0):
    rng = np.random.default_rng(seed)
    m = [rng.choice(d, len(d)).mean() for _ in range(n)]
    return np.percentile(m, [5, 95])


def main():
    plan = list(csv.DictReader(open(PLAN)))
    res = {}           # run_id -> {mode: (run, metrics)}
    for row in plan:
        rr = {}
        for m in MODES:
            r = load(m, row)
            if r is not None:
                rr[m] = (r, metrics(r))
        if len(rr) == len(MODES):
            res[row["run_id"]] = rr
        else:
            print(f"{row['run_id']}: {len(rr)}/{len(MODES)} runs available, skipped")
    if not res:
        raise SystemExit("no complete placements yet")
    rows = {r["run_id"]: r for r in plan}
    shapes = [s for s in ("straight", "circle", "figure8") if any(rows[i]["shape"] == s for i in res)]

    # ---- 1. summary --------------------------------------------------------------
    print("\n1. mean ± sd over placements (scored from 3 s)")
    print(f"   {'shape':9s} {'n':>2s} {'controller':22s} {'RMS track':>13s} {'cross-track':>13s} {'max err':>13s}")
    for sh in shapes:
        ids = [i for i in res if rows[i]["shape"] == sh]
        for m in MODES:
            v = {k: np.array([res[i][m][1][k] for i in ids]) * 100 for k in ("rms", "xt_mean", "max")}
            print(f"   {sh:9s} {len(ids):2d} {CTRL[m][0]:22s} " +
                  " ".join(f"{v[k].mean():6.1f} ± {v[k].std():4.1f}" for k in ("rms", "xt_mean", "max")) + "  cm")
        print()

    # ---- 2. paired ----------------------------------------------------------------
    print("2. KNODE corrector vs f_known corrector, paired by placement (positive = KNODE better)")
    for sh in shapes:
        ids = [i for i in res if rows[i]["shape"] == sh]
        for k, lab in (("rms", "RMS track"), ("xt_mean", "cross-track")):
            f = np.array([res[i]["fknown"][1][k] for i in ids]) * 100
            kn = np.array([res[i]["knode"][1][k] for i in ids]) * 100
            d = f - kn
            lo, hi = boot_ci(d) if len(d) > 1 else (np.nan, np.nan)
            print(f"   {sh:9s} {lab:12s} KNODE better in {np.sum(d > 0)}/{len(d)}   "
                  f"mean diff {d.mean():+5.2f} cm [{lo:+.2f}, {hi:+.2f}]  ({100 * d.mean() / f.mean():+.0f}%)")
    print("   [ ] = 90% bootstrap CI over placements; few placements, treat as rough")

    # ---- 3. per placement ----------------------------------------------------------
    print("\n3. per placement: RMS tracking error (cm)")
    print(f"   {'id':4s} {'shape':9s} {'loose':>5s} {'packed':>6s} {'L≠R':>5s} " +
          "".join(f"{CTRL[m][0]:>22s}" for m in MODES))
    out_rows = []
    for i, rr in res.items():
        p = rows[i]
        ex = "  <- example" if p["example"] == "1" else ""
        print(f"   {i:4s} {p['shape']:9s} {p['loose']:>5s} {p['packed']:>6s} {p['lr_differ']:>5s} " +
              "".join(f"{rr[m][1]['rms'] * 100:22.1f}" for m in MODES) + ex)
        for m in MODES:
            mt = rr[m][1]
            out_rows.append(dict(run_id=i, shape=p["shape"], controller=m, rms_cm=mt["rms"] * 100,
                                 cross_track_cm=mt["xt_mean"] * 100, max_cm=mt["max"] * 100,
                                 mean_abs_dw=mt["corr_w"], mean_abs_dv=mt["corr_v"], t_end=mt["t_end"]))
    os.makedirs(PLOT_DIR, exist_ok=True)
    with open(os.path.join(PLOT_DIR, "batch_results.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out_rows[0])); w.writeheader(); w.writerows(out_rows)

    # ---- example figures ------------------------------------------------------------
    for sh in shapes:
        ex = [i for i in res if rows[i]["shape"] == sh and rows[i]["example"] == "1"]
        if not ex:
            continue
        i = ex[0]; dur = float(rows[i]["duration"]) - T_EVAL
        plot_shape(res[i], box_for(res[i]),
                   f"{TITLES[sh]} ({i}, {dur:.0f} s): original controller vs + corrective twist (MPC, 2 s horizon)",
                   os.path.join(PLOT_DIR, f"batch_{sh}_example.png"), CTRL)

    # ---- summary figure ----------------------------------------------------------------
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm
    from matplotlib.lines import Line2D
    norm = LogNorm(data.MAP_REMAP["soft"], data.MAP_REMAP["packed"])
    xs, ys, kphi = load_map(data.VAL_MAP)
    fig = plt.figure(figsize=(6.0 * len(shapes), 11.5), facecolor="white")
    gs = fig.add_gridspec(2, len(shapes), height_ratios=[1.25, 1], hspace=0.5, wspace=0.22)
    for j, sh in enumerate(shapes):
        ids = [i for i in res if rows[i]["shape"] == sh]
        ax = fig.add_subplot(gs[0, j])
        im = draw_map(ax, xs, ys, kphi, (xs[0], xs[-1], ys[0], ys[-1]), norm)
        for i in ids:
            for m in ("fknown", "knode"):
                r, _ = res[i][m]; k = r.t >= T_EVAL
                ax.plot(*r.pose[k, :2].T, color=CTRL[m][1], lw=1.4, ls=CTRL[m][2])
            r = res[i]["knode"][0]
            ax.plot(r.cols["ref_x"], r.cols["ref_y"], color=C_REF, lw=0.8, ls=":")
            k0 = np.searchsorted(r.t, T_EVAL)
            ax.annotate(i, r.pose[k0, :2], xytext=(4, 4), textcoords="offset points", fontsize=8,
                        color="#1f1f1f", fontweight="bold")
        ax.set_title(f"{TITLES[sh]}: {len(ids)} placements", fontsize=11, loc="left")

        # paired per-placement errors: original / f_known / KNODE, one row per placement
        a = fig.add_subplot(gs[1, j])
        order = sorted(ids, key=lambda i: res[i]["fknown"][1]["rms"])
        for y, i in enumerate(order):
            vals = [res[i][m][1]["rms"] * 100 for m in ("fknown", "knode")]
            a.plot(vals, [y, y], color="#c8c8c8", lw=2, zorder=1)
            for m, v in zip(("fknown", "knode"), vals):
                a.scatter(v, y, s=70, color=CTRL[m][1], edgecolor="white", linewidth=2, zorder=3,
                          marker="o" if m == "knode" else "D")
        a.set_yticks(range(len(order))); a.set_yticklabels(order, fontsize=8)
        a.set_xlim(left=0)
        fk = np.mean([res[i]["fknown"][1]["rms"] for i in ids]) * 100
        kn = np.mean([res[i]["knode"][1]["rms"] for i in ids]) * 100
        base = np.mean([res[i]["base"][1]["rms"] for i in ids]) * 100
        wins = sum(res[i]["knode"][1]["rms"] < res[i]["fknown"][1]["rms"] for i in ids)
        a.set_title(f"RMS tracking error per placement (KNODE better in {wins}/{len(ids)})\n"
                    f"mean: f_known {fk:.1f} cm, KNODE {kn:.1f} cm\n"
                    f"(original controller, not shown: {base:.0f} cm)", fontsize=10, loc="left")
        a.set_xlabel("cm", fontsize=9, color="#5c5c5c")
        style_axes(a); a.grid(axis="y", visible=False)
    cb = fig.colorbar(im, ax=fig.axes[0::2], orientation="horizontal", fraction=0.02, pad=0.09, aspect=60)
    cb.set_label("soil Kphi, Pa/m (white = loose, grey = packed)", fontsize=8, color="#5c5c5c")
    cb.outline.set_visible(False)
    leg = [Line2D([], [], color=C_REF, lw=1, ls=":", label="reference"),
           Line2D([], [], color=CTRL["fknown"][1], lw=2, ls=CTRL["fknown"][2], marker="D", label=CTRL["fknown"][0]),
           Line2D([], [], color=CTRL["knode"][1], lw=2, marker="o", label=CTRL["knode"][0])]
    fig.legend(handles=leg, loc="upper right", ncol=3, frameon=False, fontsize=10, bbox_to_anchor=(0.98, 0.965))
    fig.suptitle("Corrective twist on the validation map: f_known vs KNODE corrector over many placements",
                 x=0.02, ha="left", y=0.99, fontsize=13, fontweight="bold")
    out = os.path.join(PLOT_DIR, "batch_summary.png")
    fig.savefig(out, dpi=130, bbox_inches="tight"); plt.close(fig)
    print(f"   wrote {out}")


if __name__ == "__main__":
    main()
