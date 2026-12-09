#!/usr/bin/env python3
"""
Figures for the closed-loop runs on the validation map (straight line,
circle, figure-eight; timed reference, ~30 s):

  --exp exp9 (default)  base controller (pure pursuit + diff drive) vs
                        base + KNODE corrective twist (MPC, 2 s horizon) vs
                        base + f_known corrective twist (ablation)
  --exp exp8            full MPC replacing the base controller, KNODE vs f_known

Metrics are taken from T_EVAL s on (the reference starts at 1 s, the rover
settles in the first seconds):
  tracking error   |position - reference(t)|   (timed: includes lagging behind)
  cross-track      distance to the path itself (ignores timing)

Usage:  ~/knode-venv/bin/python -m knode.mpc_figures [--exp exp9|exp8]
Writes data_collection/plots/knode/<exp>_<shape>.png and <exp>_overview.png,
and prints the metric table.
"""

import argparse
import os

import numpy as np

from knode import data
from knode.compare import PLOT_DIR
from knode.shape_figures import SHAPES, TITLES, draw_map, load_map, style_axes

C_REF, C_FK, C_KN, C_AB = "#1f1f1f", "#f47230", "#257de0", "#8a8a8a"
T_EVAL = 3.0
EXPS = {   # mode -> (label, colour, linestyle); drawn in this order, KNODE last (on top)
    "exp8": {"fknown": ("f_known MPC", C_FK, "--"), "knode": ("KNODE MPC", C_KN, "-")},
    "exp9": {"base": ("original controller", C_FK, "--"),
             "fknown": ("+ f_known corrector", C_AB, "-."),
             "knode": ("+ KNODE corrector", C_KN, "-")},
}
TITLE = {"exp8": "full MPC (2 s horizon) replacing the controller",
         "exp9": "pure pursuit + diff drive, with and without the corrective twist (MPC, 2 s horizon)"}
CTRL = EXPS["exp9"]
EXP = "exp9"


def load(ctrl, shape):
    p = os.path.join(data.LOGS_DIR, f"{EXP}_{ctrl}_{shape}_{data.VAL_MAP}.csv")
    if not os.path.exists(p):
        return None
    r = data.load_run(p)
    pp = p[:-4] + "_pred.csv"
    r.pred = np.loadtxt(pp, delimiter=",", skiprows=1) if os.path.exists(pp) else None
    return r


def path_dist(xy, ref_xy):
    """Distance from each point to the reference polyline (dense: logged at 50 Hz)."""
    d = np.full(len(xy), np.inf)
    a, b = ref_xy[:-1], ref_xy[1:]
    keep = np.linalg.norm(b - a, axis=1) > 1e-6
    a, b = a[keep], b[keep]
    ab = b - a
    for i0 in range(0, len(xy), 500):
        P = xy[i0:i0 + 500, None, :]
        t = np.clip(((P - a) * ab).sum(-1) / (ab * ab).sum(-1), 0, 1)
        d[i0:i0 + 500] = np.linalg.norm(P - (a + t[..., None] * ab), axis=-1).min(1)
    return d


def metrics(r):
    m = r.t >= T_EVAL
    xy = r.pose[:, :2]
    ref = np.c_[r.cols["ref_x"], r.cols["ref_y"]]
    e = np.linalg.norm(xy - ref, axis=1)
    xt = path_dist(xy[m], ref)
    dw = np.abs(np.diff(r.u[m, 1]))
    corr = (np.mean(np.abs(r.cols["corr_omega"][m])), np.mean(np.abs(r.cols["corr_v"][m]))) \
        if "corr_omega" in r.cols else (np.nan, np.nan)
    return dict(rms=np.sqrt(np.mean(e[m] ** 2)), max=e[m].max(), final=e[-1],
                xt_mean=xt.mean(), xt_max=xt.max(), dw=dw.mean() / r.dt,
                solve=np.median(r.cols["solve_ms"][m]), err=e, t_end=r.t[-1],
                corr_w=corr[0], corr_v=corr[1])


def box_for(rr, margin=0.5, min_aspect=0.75):
    """Map extent around all runs + reference, at least min_aspect wide per unit height."""
    allxy = np.vstack([r.pose[:, :2] for r, _ in rr.values()]
                      + [np.c_[r.cols["ref_x"], r.cols["ref_y"]] for r, _ in rr.values()])
    lo, hi = allxy.min(0) - margin, allxy.max(0) + margin
    pad = max(0.0, (min_aspect * (hi[1] - lo[1]) - (hi[0] - lo[0])) / 2)
    return (lo[0] - pad, hi[0] + pad, lo[1], hi[1])


def plot_shape(rr, box, suptitle, out, ctrl=None):
    """Detail figure for one placement. rr: mode -> (run, metrics), in drawing order."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm
    from matplotlib.lines import Line2D
    CTRL = ctrl or EXPS["exp9"]
    modes = [c for c in CTRL if c in rr]
    norm = LogNorm(data.MAP_REMAP["soft"], data.MAP_REMAP["packed"])
    xs, ys, kphi = load_map(data.VAL_MAP)
    legend = [Line2D([], [], color=C_REF, lw=1.2, ls=":", label="reference path")] + \
             [Line2D([], [], color=CTRL[c][1], lw=2, ls=CTRL[c][2], label=CTRL[c][0]) for c in modes]
    rk, mk = rr["knode"]
    t_max = max(r.t[-1] for r, _ in rr.values())
    fig = plt.figure(figsize=(16, 10.5), facecolor="white")
    gs = fig.add_gridspec(3, 3, width_ratios=[1.25, 1, 1], hspace=0.5, wspace=0.28)
    ax_map = fig.add_subplot(gs[:, 0])
    ax_err = fig.add_subplot(gs[0, 1:]); ax_soil = fig.add_subplot(gs[1, 1:])
    ax_w = fig.add_subplot(gs[2, 1]); ax_v = fig.add_subplot(gs[2, 2])

    im = draw_map(ax_map, xs, ys, kphi, box, norm)
    ax_map.set_anchor("N")
    ref = np.c_[rk.cols["ref_x"], rk.cols["ref_y"]]
    ax_map.plot(*ref.T, color=C_REF, lw=1.2, ls=":")
    for c in modes:
        r, _ = rr[c]; lab, col, ls = CTRL[c]
        m = r.t >= T_EVAL
        ax_map.plot(*r.pose[m, :2].T, color=col, lw=2, ls=ls)
        if r.pred is not None and c == "knode":            # the 2 s plan every 4 s
            for tp in np.unique(r.pred[:, 0]):
                if tp >= T_EVAL and int(round(tp)) % 4 == 0:
                    P = r.pred[r.pred[:, 0] == tp]
                    ax_map.plot(P[:, 2], P[:, 3], color=col, lw=4, alpha=0.25, solid_capstyle="round")
    ax_map.scatter(*rk.pose[np.searchsorted(rk.t, T_EVAL), :2], s=80, facecolor="white",
                   edgecolor=C_REF, lw=2, zorder=6)
    ax_map.set_title("Driven paths (faint blue strokes = KNODE's 2 s plans, every 4 s)",
                     fontsize=10, loc="left")
    cb = fig.colorbar(im, ax=ax_map, orientation="horizontal", fraction=0.04, pad=0.08, aspect=40)
    cb.set_label("soil Kphi, Pa/m (white = loose, grey = packed)", fontsize=8, color="#5c5c5c")
    cb.ax.tick_params(labelsize=7, colors="#5c5c5c"); cb.outline.set_visible(False)

    corr_panel = "corr_omega" in rk.cols
    for c in modes:
        r, mt = rr[c]; lab, col, ls = CTRL[c]
        m = r.t >= T_EVAL
        ax_err.plot(r.t[m], mt["err"][m] * 100, color=col, lw=2, ls=ls)
        ax_w.plot(r.t[m], r.s[m, 2], color=col, lw=1.6, ls=ls)
        if corr_panel:
            if c != "base":
                ax_v.plot(r.t[m], r.cols["corr_omega"][m], color=col, lw=1.6, ls=ls)
        else:
            ax_v.plot(r.t[m], r.s[m, 0], color=col, lw=1.6, ls=ls)
    rms_txt = ", ".join(f"{CTRL[c][0]} {rr[c][1]['rms'] * 100:.1f} cm" for c in modes)
    ax_err.set_title(f"Tracking error to the timed reference (RMS: {rms_txt})", fontsize=10, loc="left")
    ax_err.set_ylabel("cm", fontsize=9, color="#5c5c5c")

    m = rk.t >= T_EVAL
    lv = np.stack([rk.cols[f"level_w{i}"] for i in range(4)], 1)[m]
    left, right = (lv[:, 0] + lv[:, 2]) / 2, (lv[:, 1] + lv[:, 3]) / 2
    ax_soil.fill_between(rk.t[m], left, right, color="#d9d9d9", lw=0)
    ax_soil.plot(rk.t[m], left, color="#5c5c5c", lw=1.5)
    ax_soil.plot(rk.t[m], right, color="#5c5c5c", lw=1.5, ls=":")
    if abs(left[-1] - right[-1]) < 0.1:      # labels would overprint
        ax_soil.text(rk.t[m][-1], left[-1], " left (solid)\n right (dotted)", fontsize=8, color="#5c5c5c", va="center")
    else:
        ax_soil.text(rk.t[m][-1], left[-1], " left", fontsize=8, color="#5c5c5c", va="center")
        ax_soil.text(rk.t[m][-1], right[-1], " right", fontsize=8, color="#5c5c5c", va="center")
    ax_soil.set_ylim(-0.05, 1.05); ax_soil.set_yticks([0, 0.5, 1])
    ax_soil.set_yticklabels(["loose", "", "packed"])
    ax_soil.set_title("Soil under the KNODE rover's left / right wheels", fontsize=10, loc="left")
    ax_w.set_title("Yaw rate", fontsize=10, loc="left"); ax_w.set_ylabel("rad/s", fontsize=9, color="#5c5c5c")
    if corr_panel:
        ax_v.axhline(0, color="#9c9c9c", lw=0.8)
        ax_v.set_title("Corrective yaw-rate command Δω", fontsize=10, loc="left")
        ax_v.set_ylabel("rad/s (command)", fontsize=9, color="#5c5c5c")
    else:
        ax_v.set_title("Forward speed", fontsize=10, loc="left")
        ax_v.set_ylabel("m/s", fontsize=9, color="#5c5c5c")
    for a in (ax_err, ax_soil, ax_w, ax_v):
        style_axes(a); a.set_xlabel("time (s)", fontsize=9, color="#5c5c5c")
        a.set_xlim(T_EVAL, t_max + (1.5 if a is ax_soil else 0.3))
    fig.legend(handles=legend, loc="upper right", ncol=len(legend), frameon=False, fontsize=10,
               bbox_to_anchor=(0.98, 0.955))
    fig.suptitle(suptitle, x=0.02, ha="left", y=0.995, fontsize=13, fontweight="bold")
    fig.savefig(out, dpi=130, bbox_inches="tight"); plt.close(fig)
    print(f"   wrote {out}")


def main():
    global CTRL, EXP
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exp", choices=list(EXPS), default="exp9")
    EXP = ap.parse_args().exp
    CTRL = EXPS[EXP]
    modes = list(CTRL)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm
    from matplotlib.lines import Line2D

    os.makedirs(PLOT_DIR, exist_ok=True)
    norm = LogNorm(data.MAP_REMAP["soft"], data.MAP_REMAP["packed"])
    xs, ys, kphi = load_map(data.VAL_MAP)
    legend = [Line2D([], [], color=C_REF, lw=1.2, ls=":", label="reference path")] + \
             [Line2D([], [], color=col, lw=2, ls=ls, label=lab) for lab, col, ls in CTRL.values()]

    res, boxes = {}, {}
    print(f"{'shape':9s} {'controller':12s} {'RMS err':>8s} {'max err':>8s} {'cross-track':>12s} "
          f"{'max xt':>7s} {'|dω/dt|':>8s} {'|Δω|':>6s} {'|Δv|':>6s} {'solve':>7s}")
    for shape in SHAPES:
        runs = {c: load(c, shape) for c in modes}
        if any(v is None for v in runs.values()):
            print(f"{shape}: missing exp8 logs, skipping")
            continue
        res[shape] = {c: (r, metrics(r)) for c, r in runs.items()}
        for c, (r, mt) in res[shape].items():
            note = "" if mt["t_end"] > 32.9 else f"  (ended at {mt['t_end']:.1f} s)"
            print(f"{shape:9s} {CTRL[c][0]:20s} {mt['rms'] * 100:6.1f}cm {mt['max'] * 100:6.1f}cm "
                  f"{mt['xt_mean'] * 100:10.1f}cm {mt['xt_max'] * 100:5.1f}cm {mt['dw']:7.2f}  "
                  f"{mt['corr_w']:5.2f} {mt['corr_v']:6.3f}  "
                  f"{mt['solve']:5.0f}ms{note}")
        boxes[shape] = box_for(res[shape])
    if not res:
        raise SystemExit("no exp8 logs: run scripts/run_exp8.sh first")

    for shape, rr in res.items():
        plot_shape(rr, boxes[shape], f"{TITLES[shape]}: {TITLE[EXP]}",
                   os.path.join(PLOT_DIR, f"{EXP}_{shape}.png"), CTRL)

    # ------------------------------------------------------------- overview
    widths = [(b[1] - b[0]) / (b[3] - b[2]) for b in (boxes[s] for s in res)]
    fig, axs = plt.subplots(1, len(res), figsize=(6.2 * sum(widths) + 2, 6.6), facecolor="white",
                            gridspec_kw={"width_ratios": widths, "wspace": 0.18})
    axs = np.atleast_1d(axs)
    for ax, (shape, rr) in zip(axs, res.items()):
        im = draw_map(ax, xs, ys, kphi, boxes[shape], norm)
        rk = rr["knode"][0]
        ax.plot(rk.cols["ref_x"], rk.cols["ref_y"], color=C_REF, lw=1.2, ls=":")
        for c in modes:
            r, _ = rr[c]; lab, col, ls = CTRL[c]
            m = r.t >= T_EVAL
            ax.plot(*r.pose[m, :2].T, color=col, lw=2, ls=ls)
        ax.set_title(f"{TITLES[shape]}: RMS tracking error\n" +
                     "\n".join(f"{CTRL[c][0]}: {rr[c][1]['rms'] * 100:.1f} cm" for c in modes),
                     fontsize=10, loc="left")
    cb = fig.colorbar(im, ax=list(axs), fraction=0.015, pad=0.02)
    cb.set_label("soil Kphi, Pa/m (white = loose, grey = packed)", fontsize=9, color="#5c5c5c")
    cb.outline.set_visible(False)
    fig.legend(handles=legend, loc="lower center", ncol=len(legend), frameon=False, fontsize=10,
               bbox_to_anchor=(0.45, -0.03))
    fig.suptitle(f"~30 s on the validation map: {TITLE[EXP]}",
                 x=0.02, ha="left", y=1.04, fontsize=13, fontweight="bold")
    out = os.path.join(PLOT_DIR, f"{EXP}_overview.png")
    fig.savefig(out, dpi=130, bbox_inches="tight"); plt.close(fig)
    print(f"   wrote {out}")


if __name__ == "__main__":
    main()
