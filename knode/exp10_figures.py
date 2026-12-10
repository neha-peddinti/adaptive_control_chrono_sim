#!/usr/bin/env python3
"""
Exp10 figures and tables: common comparison under sensor noise
(src/experiments/exp10_noisy_compare.cpp, runs: scripts/run_exp10.sh).

Every mode uses the same controller (pure pursuit + MPPI twist corrector) and the
same noisy sensing / dead-reckoned feedback; only the corrector's model differs:
    base    pure pursuit alone
    fknown  f_known (lag + gain model)            -- shared baseline
    dob     f_known + disturbance observer
    knode   f_known + KNODE residual

Metrics (ground truth, scored from T_EVAL = 4 s, when the correctors start):
  RMS tracking error   |p_true - reference(t)|, timed reference
  final position error |p_true - reference| at the end of the run (time based)
  RMS controller error |p_est - reference(t)|: what the controller sees and minimises
  final estimate drift |p_est - p_true| at the end (identical sensing for all modes)
  per-lap RMS tracking error (circles)

Writes data_collection/plots/knode/exp10_<tag>/exp10_<run>_{trajectories,error_vs_time}.png,
exp10_<run>_per_lap.png (circles), exp10_summary.png, exp10_summary.md and
docs/latex/exp10_tables_<tag>.tex.

Usage:  ~/knode-venv/bin/python -m knode.exp10_figures [--tag n1_s42]
"""

import argparse
import json
import os

import numpy as np

from knode import data
from knode.compare import PLOT_DIR as PLOT_ROOT
from knode.shape_figures import draw_map, load_map, style_axes

T_EVAL, T_REF0 = 4.0, 2.0   # correctors start / reference starts (exp10_noisy_compare.cpp)
MODES = {   # mode -> (label, colour, linestyle); drawn in this order, KNODE last (on top)
    "base":   ("pure pursuit only", "#8a8a8a", ":"),
    "fknown": ("+ f_known corrector (baseline)", "#f47230", "--"),
    "dob":    ("+ DOB corrector", "#9b3fb5", "-."),
    "knode":  ("+ KNODE corrector", "#257de0", "-"),
}
BAND, PATCH = "band_map_seed_42", "patch_map_p0.4_s6_seed42"
R_BAND = 2.24
RUNS = {   # run id -> (title, shape, map, circle centre offset from band centre or None)
    "bandE1": ("Band map E1: circle concentric with the bands, 5 laps", "circle", BAND, (0.0, 0.0)),
    "bandE2": ("Band map E2: circle 1.5 m off the band centre, 5 laps", "circle", BAND, (1.5, 0.0)),
    "fig8":   ("Random patch map: figure-8 (R 1.0 m)", "figure8", PATCH, None),
}
LATEX_DIR = os.path.join(data.PKG_DIR, "docs", "latex")


def rms(x):
    return float(np.sqrt(np.mean(np.asarray(x) ** 2))) if len(x) else np.nan


def analyse(r, v_ref, lap_len):
    c = r.cols
    xy = r.pose[:, :2]
    ref = np.c_[c["ref_x"], c["ref_y"]]
    est = np.c_[c["x_est"], c["y_est"]]
    trk = np.linalg.norm(xy - ref, axis=1)
    trk_est = np.linalg.norm(est - ref, axis=1)
    drift = np.linalg.norm(est - xy, axis=1)
    m = r.t >= T_EVAL
    out = dict(t=r.t, xy=xy, est=est, trk=trk, trk_est=trk_est, drift=drift, m=m, t_end=float(r.t[-1]),
               rms_track=rms(trk[m]), final=float(trk[-1]), max_track=float(trk[m].max()),
               rms_est=rms(trk_est[m]), drift_end=float(drift[-1]),
               corr_v=float(np.mean(np.abs(c["corr_v"][m]))), corr_w=float(np.mean(np.abs(c["corr_omega"][m]))))
    if lap_len:
        lap = np.floor(np.maximum(r.t - T_REF0, 0) * v_ref / lap_len).astype(int)
        out["laps"] = [rms(trk[m & (lap == k)]) for k in range(int(lap[m].max()) + 1)
                       if np.any(m & (lap == k)) and np.sum(m & (lap == k)) > 50]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="n1_adis16470_s42", help="run-id suffix (noise, seed) from run_exp10.sh")
    args = ap.parse_args()
    global PLOT_DIR, LATEX
    PLOT_DIR = os.path.join(PLOT_ROOT, f"exp10_{args.tag}")
    LATEX = os.path.join(LATEX_DIR, f"exp10_tables_{args.tag}.tex")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm
    from matplotlib.lines import Line2D

    norm = LogNorm(data.MAP_REMAP["soft"], data.MAP_REMAP["packed"])
    bc = np.array(json.load(open(os.path.join(data.PKG_DIR, "maps", BAND + ".json")))["center"])
    os.makedirs(PLOT_DIR, exist_ok=True)
    res = {}
    for rid, (title, shape, mp, off) in RUNS.items():
        runs = {}
        for mode in MODES:
            p = os.path.join(data.LOGS_DIR, f"exp10_{mode}_{shape}_{mp}_{rid}_{args.tag}.csv")
            done = os.path.join(data.LOGS_DIR, "run_logs", f"exp10_{mode}_{rid}_{args.tag}.log")
            if os.path.exists(p) and os.path.exists(done) and "Done (" in open(done).read():
                runs[mode] = data.load_run(p)
        if len(runs) < len(MODES):
            print(f"{rid}: missing {[m for m in MODES if m not in runs]}, skipped")
            continue
        # v_ref from the reference itself: arc rate of the timed reference
        rr = runs["base"].cols
        seg = np.hypot(np.diff(rr["ref_x"]), np.diff(rr["ref_y"]))
        v_ref = float(np.median(seg[seg > 0] / np.diff(runs["base"].t)[seg > 0]))
        lap_len = 2 * np.pi * R_BAND if shape == "circle" else None
        res[rid] = {m: analyse(r, v_ref, lap_len) for m, r in runs.items()}
        res[rid]["_meta"] = dict(title=title, shape=shape, map=mp, v_ref=v_ref,
                                 centre=bc + np.array(off) if off is not None else None,
                                 ref=np.c_[rr["ref_x"], rr["ref_y"]], dur=float(runs["base"].t[-1]))
    if not res:
        raise SystemExit("no exp10 logs: run scripts/run_exp10.sh")

    # ---- tables -----------------------------------------------------------------------------
    cols = [("rms_track", "RMS tracking error"), ("final", "final position error"),
            ("rms_est", "RMS controller error (estimated pose)"), ("drift_end", "final estimate drift")]
    md = ["# Exp10: common comparison under sensor noise\n",
          f"Run tag `{args.tag}`. Errors in cm against ground truth, scored from {T_EVAL:g} s. Same controller "
          "(pure pursuit + MPPI corrector) and same noisy sensing / dead-reckoned feedback for every mode; "
          "only the corrector's model differs. KNODE model proprio_seed0. Single run per cell.\n"]
    for rid, rr in res.items():
        meta = rr["_meta"]
        md += [f"\n## {meta['title']}  (v_ref {meta['v_ref']:.2f} m/s, {meta['dur']:.0f} s)\n",
               "| controller | " + " | ".join(c[1] for c in cols) + " |", "|---|" + "---|" * len(cols)]
        print(f"\n{meta['title']}   (cm)")
        print(f"   {'controller':32s}" + "".join(f"{c[1][:22]:>24s}" for c in cols))
        for m in MODES:
            vals = [rr[m][k] * 100 for k, _ in cols]
            print(f"   {MODES[m][0]:32s}" + "".join(f"{v:24.1f}" for v in vals))
            md.append(f"| {MODES[m][0]} | " + " | ".join(f"{v:.1f}" for v in vals) + " |")
        if "laps" in rr["knode"]:
            n = min(len(rr[m]["laps"]) for m in MODES)
            md += ["", "RMS tracking error per lap (cm):", "",
                   "| controller | " + " | ".join(f"lap {k + 1}" for k in range(n)) + " |", "|---|" + "---|" * n]
            for m in MODES:
                md.append(f"| {MODES[m][0]} | " + " | ".join(f"{v * 100:.1f}" for v in rr[m]["laps"][:n]) + " |")
    with open(os.path.join(PLOT_DIR, "exp10_summary.md"), "w") as f:
        f.write("\n".join(md) + "\n")
    write_latex(res, args.tag)

    legend = lambda: [Line2D([], [], color="#1f1f1f", lw=1.2, ls=(0, (1, 1)), label="reference")] + \
        [Line2D([], [], color=MODES[m][1], lw=2, ls=MODES[m][2], label=MODES[m][0]) for m in MODES]

    for rid, rr in res.items():
        meta = rr["_meta"]
        xs, ys, kphi = load_map(meta["map"])
        # ---- trajectories ------------------------------------------------------------------
        allxy = np.vstack([meta["ref"]] + [rr[m]["xy"] for m in MODES])
        pad = 0.6
        lo, hi = allxy.min(0) - pad, allxy.max(0) + pad
        fig, ax = plt.subplots(figsize=(8.5, 7.5), facecolor="white")
        im = draw_map(ax, xs, ys, kphi, (lo[0], hi[0], lo[1], hi[1]), norm)
        ax.plot(*meta["ref"].T, color="#1f1f1f", lw=1.2, ls=(0, (1, 1)))
        for m in MODES:
            a = rr[m]
            ax.plot(*a["xy"][a["m"]].T, color=MODES[m][1], lw=1.6, ls=MODES[m][2])
        ax.scatter(*meta["ref"][0], s=80, facecolor="white", edgecolor="#1f1f1f", lw=2, zorder=6)
        ax.set_title(f"{meta['title']}: true trajectories (start = open circle)", fontsize=11, loc="left")
        cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
        cb.set_label("soil Kphi, Pa/m (white = loose, grey = packed)", fontsize=8, color="#5c5c5c")
        cb.outline.set_visible(False)
        ax.legend(handles=legend(), loc="upper right", fontsize=8, frameon=True, framealpha=0.9)
        fig.savefig(os.path.join(PLOT_DIR, f"exp10_{rid}_trajectories.png"), dpi=130, bbox_inches="tight")
        plt.close(fig)

        # ---- error vs time -----------------------------------------------------------------
        fig, (a0, a1) = plt.subplots(2, 1, figsize=(10, 7), sharex=True, facecolor="white",
                                     gridspec_kw={"height_ratios": [2, 1], "hspace": 0.12})
        for m in MODES:
            a = rr[m]
            a0.plot(a["t"][a["m"]], a["trk"][a["m"]] * 100, color=MODES[m][1], lw=1.4, ls=MODES[m][2],
                    label=MODES[m][0])
        a0.set_ylabel("tracking error (cm)\ntrue pose vs timed reference", fontsize=9, color="#5c5c5c")
        a0.set_title(f"{meta['title']}: tracking error (top) and dead-reckoning drift (bottom)",
                     fontsize=11, loc="left")
        a0.set_ylim(bottom=0)
        a0.legend(fontsize=8, frameon=False, loc="upper left")
        for m in MODES:
            a = rr[m]
            a1.plot(a["t"], a["drift"] * 100, color=MODES[m][1], lw=1.2, ls=MODES[m][2])
        a1.set_ylabel("estimate drift (cm)\n|estimated - true|", fontsize=9, color="#5c5c5c")
        a1.set_xlabel("time (s)", fontsize=9, color="#5c5c5c")
        a1.set_ylim(bottom=0)
        for x in (a0, a1):
            style_axes(x)
        fig.savefig(os.path.join(PLOT_DIR, f"exp10_{rid}_error_vs_time.png"), dpi=130, bbox_inches="tight")
        plt.close(fig)

        # ---- per lap -----------------------------------------------------------------------
        if "laps" in rr["knode"]:
            n = min(len(rr[m]["laps"]) for m in MODES)
            fig, ax = plt.subplots(figsize=(9, 4.2), facecolor="white")
            w = 0.2
            for j, m in enumerate(MODES):
                v = [x * 100 for x in rr[m]["laps"][:n]]
                bars = ax.bar(np.arange(n) + (j - 1.5) * w, v, w * 0.92, color=MODES[m][1], label=MODES[m][0])
                for b, val in zip(bars, v):
                    ax.text(b.get_x() + b.get_width() / 2, val, f"{val:.0f}", ha="center", va="bottom",
                            fontsize=7, color="#1f1f1f")
            ax.set_xticks(range(n)); ax.set_xticklabels([f"lap {k + 1}" for k in range(n)])
            ax.set_ylabel("RMS tracking error (cm)", fontsize=9, color="#5c5c5c")
            ax.set_title(f"{meta['title']}: error per lap", fontsize=11, loc="left")
            ax.legend(fontsize=8, frameon=False)
            style_axes(ax); ax.grid(axis="x", visible=False)
            fig.savefig(os.path.join(PLOT_DIR, f"exp10_{rid}_per_lap.png"), dpi=130, bbox_inches="tight")
            plt.close(fig)

    # ---- summary bars ------------------------------------------------------------------------
    fig, axs = plt.subplots(1, 2, figsize=(13, 4.5), facecolor="white")
    for ax, (k, lab) in zip(axs, (("rms_track", "RMS tracking error (cm)"), ("final", "final position error (cm)"))):
        w = 0.2
        for j, m in enumerate(MODES):
            v = [res[r][m][k] * 100 for r in res]
            bars = ax.bar(np.arange(len(res)) + (j - 1.5) * w, v, w * 0.92, color=MODES[m][1], label=MODES[m][0])
            for b, val in zip(bars, v):
                ax.text(b.get_x() + b.get_width() / 2, val, f"{val:.1f}", ha="center", va="bottom",
                        fontsize=7, color="#1f1f1f")
        ax.set_xticks(range(len(res))); ax.set_xticklabels([r for r in res])
        ax.set_title(lab, fontsize=11, loc="left")
        style_axes(ax); ax.grid(axis="x", visible=False)
    axs[0].legend(fontsize=8, frameon=False)
    fig.suptitle("Exp10: same controller and noisy sensing, different corrector models", x=0.02, ha="left",
                 fontsize=12, fontweight="bold")
    fig.savefig(os.path.join(PLOT_DIR, "exp10_summary.png"), dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(f"\nwrote {PLOT_DIR}/exp10_*.png, exp10_summary.md and {LATEX}")


def write_latex(res, tag):
    lab = {"base": "Pure pursuit only", "fknown": "+ $f_\\text{known}$ corrector (baseline)",
           "dob": "+ DOB corrector", "knode": "+ KNODE corrector"}
    L = ["% Exp10 tables (knode/exp10_figures.py). Needs \\usepackage{booktabs,amsmath}.",
         f"% Run tag {tag}. Errors in cm vs ground truth, scored from {T_EVAL:g} s.", ""]
    for rid, rr in res.items():
        meta = rr["_meta"]
        best = {k: min(rr[m][k] for m in MODES if m != "base") for k in ("rms_track", "final")}
        fmt = lambda m, k: (f"\\textbf{{{rr[m][k] * 100:.1f}}}" if m != "base" and rr[m][k] == best[k]
                            else f"{rr[m][k] * 100:.1f}")
        L += ["\\begin{table}[t]", "\\centering",
              f"\\caption{{{meta['title']} ($v_\\text{{ref}}$ = {meta['v_ref']:.2f} m/s, {meta['dur']:.0f} s). "
              "Same controller and noisy dead-reckoned feedback for every row; only the corrector's model differs. "
              "Errors in cm against ground truth; best corrector in bold.}",
              f"\\label{{tab:exp10_{rid}}}",
              "\\begin{tabular}{lcccc}", "\\toprule",
              "Controller & RMS tracking & Final position & RMS controller & Final estimate \\\\",
              " & error & error & error (estimate) & drift \\\\", "\\midrule"]
        for m in MODES:
            L.append(f"{lab[m]} & {fmt(m, 'rms_track')} & {fmt(m, 'final')} & {rr[m]['rms_est'] * 100:.1f} & "
                     f"{rr[m]['drift_end'] * 100:.1f} \\\\")
        L += ["\\bottomrule", "\\end{tabular}", "\\end{table}", ""]
    os.makedirs(os.path.dirname(LATEX), exist_ok=True)
    with open(LATEX, "w") as f:
        f.write("\n".join(L))


if __name__ == "__main__":
    main()
