#!/usr/bin/env python3
"""
Large map-only trajectory figures for the exp9 batch example placements
(straight line bs1, two-lap circle bc1, figure-eight bf1): reference path and
original controller / + f_known corrector / + KNODE corrector over the soil map.

Usage:  ~/knode-venv/bin/python -m knode.batch_maps [--ids bs1 bc1 bf1]
Writes data_collection/plots/knode/batch_map_<shape>.png
"""

import argparse
import csv
import os

import numpy as np

from knode import data
from knode.compare import PLOT_DIR
from knode.exp9_batch import CTRL, MODES, load
from knode.mpc_figures import T_EVAL, metrics
from knode.plan_exp9_batch import PLAN
from knode.shape_figures import TITLES, load_map

LABEL = {"straight": "Straight line", "circle": "Circle (2 laps)", "figure8": "Figure-eight"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids", nargs="*", default=["bs1", "bc1", "bf1"])
    args = ap.parse_args()

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm
    from matplotlib.lines import Line2D

    plan = {r["run_id"]: r for r in csv.DictReader(open(PLAN))}
    xs, ys, kphi = load_map(data.VAL_MAP)
    norm = LogNorm(data.MAP_REMAP["soft"], data.MAP_REMAP["packed"])

    for rid in args.ids:
        row = plan[rid]
        runs = {m: load(m, row) for m in MODES}
        if any(r is None for r in runs.values()):
            print(f"{rid}: missing runs, skipped"); continue
        mt = {m: metrics(r) for m, r in runs.items()}
        sec = float(row["duration"]) - T_EVAL

        allxy = np.vstack([r.pose[r.t >= T_EVAL, :2] for r in runs.values()]
                          + [np.c_[runs["knode"].cols["ref_x"], runs["knode"].cols["ref_y"]]])
        lo, hi = allxy.min(0) - 0.35, allxy.max(0) + 0.35
        span = max(hi - lo)
        mid = (lo + hi) / 2
        lo, hi = mid - span / 2, mid + span / 2                  # square view

        fig, ax = plt.subplots(figsize=(12, 11), facecolor="white")
        im = ax.imshow(kphi, origin="lower", cmap="Greys", norm=norm, alpha=0.55,
                       extent=[xs[0], xs[-1], ys[0], ys[-1]], interpolation="nearest")
        r0 = runs["knode"]
        ax.plot(r0.cols["ref_x"], r0.cols["ref_y"], color="#1f1f1f", lw=1.8, ls=":", zorder=3)
        for m in MODES:
            r = runs[m]; lab, col, ls = CTRL[m]
            k = r.t >= T_EVAL
            ax.plot(*r.pose[k, :2].T, color=col, lw=3.0 if m == "knode" else 2.6, ls=ls,
                    zorder=5 if m == "knode" else 4, solid_capstyle="round")
            ax.scatter(*r.pose[-1, :2], s=110, color=col, edgecolor="white", linewidth=2, zorder=7)
        ref_end = np.array([r0.cols["ref_x"][-1], r0.cols["ref_y"][-1]])
        ax.scatter(*ref_end, s=260, marker="X", color="#1f1f1f", edgecolor="white", linewidth=1.5, zorder=9)
        k0 = np.searchsorted(r0.t, T_EVAL)
        ax.scatter(*r0.pose[k0, :2], s=200, facecolor="white", edgecolor="#1f1f1f", lw=2.5, zorder=8)
        ax.set_xlim(lo[0], hi[0]); ax.set_ylim(lo[1], hi[1]); ax.set_aspect("equal")
        ax.set_xlabel("x (m)", fontsize=14, color="#5c5c5c"); ax.set_ylabel("y (m)", fontsize=14, color="#5c5c5c")
        ax.tick_params(labelsize=12, colors="#5c5c5c")
        ax.set_title(f"{LABEL[row['shape']]} ({rid}, {sec:.0f} s, validation map)",
                     fontsize=18, fontweight="bold", loc="left", pad=12)

        handles = [Line2D([], [], color="#1f1f1f", lw=1.8, ls=":", label="reference path")]
        for m in MODES:
            lab, col, ls = CTRL[m]
            handles.append(Line2D([], [], color=col, lw=3, ls=ls,
                                  label=f"{lab}: RMS {mt[m]['rms'] * 100:.1f} cm, "
                                        f"final {mt[m]['final'] * 100:.1f} cm"))
        handles += [Line2D([], [], ls="", marker="o", ms=13, mfc="white", mec="#1f1f1f", mew=2.5,
                           label="start (3 s, after settling)"),
                    Line2D([], [], ls="", marker="o", ms=10, mfc="#5c5c5c", mec="white",
                           label="where each rover ends"),
                    Line2D([], [], ls="", marker="X", ms=14, mfc="#1f1f1f", mec="white",
                           label="where the reference is at the end")]
        ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.07), ncol=2,
                  fontsize=12, frameon=False, handlelength=4)
        if row["shape"] == "straight":       # cm-scale differences: zoom on the end
            ins = ax.inset_axes([0.04, 0.58, 0.38, 0.38])
            ins.imshow(kphi, origin="lower", cmap="Greys", norm=norm, alpha=0.55,
                       extent=[xs[0], xs[-1], ys[0], ys[-1]], interpolation="nearest")
            ins.plot(r0.cols["ref_x"], r0.cols["ref_y"], color="#1f1f1f", lw=1.8, ls=":")
            for m in MODES:
                r = runs[m]; lab, col, ls = CTRL[m]
                k = r.t >= T_EVAL
                ins.plot(*r.pose[k, :2].T, color=col, lw=3, ls=ls)
                ins.scatter(*r.pose[-1, :2], s=120, color=col, edgecolor="white", linewidth=2, zorder=7)
            ins.scatter(*ref_end, s=260, marker="X", color="#1f1f1f", edgecolor="white", linewidth=1.5, zorder=9)
            ends = np.vstack([runs[m].pose[-1, :2] for m in MODES] + [ref_end])
            c = ends.mean(0); h = max(0.12, np.ptp(ends, axis=0).max() * 0.8)
            ins.set_xlim(c[0] - h, c[0] + h); ins.set_ylim(c[1] - h, c[1] + h); ins.set_aspect("equal")
            ins.tick_params(labelsize=9, colors="#5c5c5c")
            ins.set_title(f"end of the run, zoomed ({2 * h * 100:.0f} cm across)", fontsize=11, loc="left")
            ax.indicate_inset_zoom(ins, edgecolor="#5c5c5c")
        cb = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
        cb.set_label("soil Kphi, Pa/m (white = loose, grey = packed)", fontsize=12, color="#5c5c5c")
        cb.ax.tick_params(labelsize=11, colors="#5c5c5c"); cb.outline.set_visible(False)
        out = os.path.join(PLOT_DIR, f"batch_map_{row['shape']}.png")
        fig.savefig(out, dpi=150, bbox_inches="tight"); plt.close(fig)
        print(f"wrote {out}")


if __name__ == "__main__":
    main()
