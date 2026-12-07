#!/usr/bin/env python3
"""
Circles on the band map (maps/band_map_seed_42.csv), mirroring main's
baselines E1_circle_center / E2_circle_offcenter, for the exp9 controllers:
original controller (pure pursuit + diff drive), + f_known corrector,
+ KNODE corrector.  Runs: scripts/run_band_circles.sh.

Metrics (scored from T_EVAL = 3 s; the correctors start at 3 s):
  RMS tracking error   |p - reference(t)|, timed reference (v_ref 0.2 m/s)
  RMS / max cross-track  signed distance to the circle, + = left of path (inside)
  final position error  |end position - path end point|, as in main's metrics.py
                        (the timed reference ends exactly at the path end)
  per-lap RMS cross-track  lap from the rover's angle around the circle centre

Writes data_collection/plots/knode/band_<E>_{trajectories,error_vs_time,per_lap}.png,
band_summary.png and band_summary.md, and prints the table.

Usage:  ~/knode-venv/bin/python -m knode.band_circles
"""

import json
import os

import numpy as np

from knode import data
from knode.compare import PLOT_DIR
from knode.mpc_figures import EXPS
from knode.shape_figures import draw_map, load_map, style_axes

MAP = "band_map_seed_42"
CTRL = EXPS["exp9"]
MODES = list(CTRL)
T_EVAL = 3.0
R = 2.24
EXPTS = {"E1": ("E1: circle concentric with the bands", (0.0, 0.0)),
         "E2": ("E2: circle 1.5 m off the band centre", (1.5, 0.0))}


def load(mode, e):
    p = os.path.join(data.LOGS_DIR, f"exp9_{mode}_circle_{MAP}_band{e}.csv")
    return data.load_run(p) if os.path.exists(p) else None


def analyse(r, centre):
    c = r.cols
    xy = r.pose[:, :2]
    d = xy - centre
    cte = R - np.hypot(d[:, 0], d[:, 1])                       # + = inside = left of a CCW path
    ang = np.unwrap(np.arctan2(d[:, 1], d[:, 0]) + np.pi / 2)   # 0 at the start (bottom)
    lap = np.clip(np.floor(ang / (2 * np.pi)), 0, 1).astype(int)
    trk = np.hypot(xy[:, 0] - c["ref_x"], xy[:, 1] - c["ref_y"])
    m = r.t >= T_EVAL
    end = np.array([centre[0], centre[1] - R])                  # path end = start point after 2 laps
    kr = (c["kphi_w1"] + c["kphi_w3"]) / 2
    kl = (c["kphi_w0"] + c["kphi_w2"]) / 2
    rms = lambda x: float(np.sqrt(np.mean(x ** 2))) if len(x) else np.nan
    return dict(t=r.t, xy=xy, cte=cte, trk=trk, m=m, kratio=kr / kl,
                rms_track=rms(trk[m]), rms_cte=rms(cte[m]), max_cte=float(np.max(np.abs(cte[m]))),
                final=float(np.linalg.norm(xy[-1] - end)), t_end=float(r.t[-1]),
                lap1=rms(cte[m & (lap == 0)]), lap2=rms(cte[m & (lap == 1)]),
                corr_w=float(np.mean(np.abs(c["corr_omega"][m]))))


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm
    from matplotlib.lines import Line2D

    meta = json.load(open(os.path.join(data.PKG_DIR, "maps", MAP + ".json")))
    bc = np.array(meta["center"])
    xs, ys, kphi = load_map(MAP)
    norm = LogNorm(data.MAP_REMAP["soft"], data.MAP_REMAP["packed"])
    os.makedirs(PLOT_DIR, exist_ok=True)
    res = {}
    for e, (title, off) in EXPTS.items():
        runs = {m: load(m, e) for m in MODES}
        if any(v is None for v in runs.values()):
            print(f"{e}: missing runs {[m for m, v in runs.items() if v is None]}, skipped")
            continue
        centre = bc + np.array(off)
        res[e] = {m: analyse(r, centre) for m, r in runs.items()}
        res[e]["_centre"] = centre
    if not res:
        raise SystemExit("no band-circle logs: run scripts/run_band_circles.sh")

    # ---- table ------------------------------------------------------------------
    cols = [("rms_track", "RMS tracking err"), ("rms_cte", "RMS cross-track"), ("max_cte", "max cross-track"),
            ("final", "final pos err"), ("lap1", "RMS cte lap 1"), ("lap2", "RMS cte lap 2")]
    md = [f"# Band-map circles ({MAP}), R = {R} m, 2 laps, v_ref 0.2 m/s\n",
          "Errors in cm, scored from 3 s. Model: KNODE proprio_seed0. Single run per cell.\n"]
    for e in res:
        md += [f"\n## {EXPTS[e][0]}\n", "| controller | " + " | ".join(c[1] for c in cols) + " |",
               "|---|" + "---|" * len(cols)]
        print(f"\n{EXPTS[e][0]}   (cm)")
        print(f"   {'controller':22s}" + "".join(f"{c[1]:>18s}" for c in cols))
        for m in MODES:
            a = res[e][m]
            vals = [a[k] * 100 for k, _ in cols]
            note = "" if a["t_end"] > 140 else f"  (ended at {a['t_end']:.0f} s)"
            print(f"   {CTRL[m][0]:22s}" + "".join(f"{v:18.1f}" for v in vals) + note)
            md.append(f"| {CTRL[m][0]} | " + " | ".join(f"{v:.1f}" for v in vals) + " |")
    with open(os.path.join(PLOT_DIR, "band_summary.md"), "w") as f:
        f.write("\n".join(md) + "\n")

    legend = lambda: [Line2D([], [], color="#1f1f1f", lw=1.2, ls=":", label="reference")] + \
        [Line2D([], [], color=CTRL[m][1], lw=2, ls=CTRL[m][2], label=CTRL[m][0]) for m in MODES]

    for e, rr in res.items():
        centre = rr["_centre"]
        # ---- trajectories ----------------------------------------------------------
        fig, ax = plt.subplots(figsize=(8, 7.2), facecolor="white")
        box = (centre[0] - R - 0.9, centre[0] + R + 0.9, centre[1] - R - 0.9, centre[1] + R + 0.9)
        im = draw_map(ax, xs, ys, kphi, box, norm)
        th = np.linspace(0, 2 * np.pi, 400)
        ax.plot(centre[0] + R * np.cos(th), centre[1] + R * np.sin(th), color="#1f1f1f", lw=1.2, ls=":")
        for m in MODES:
            a = rr[m]
            ax.plot(*a["xy"][a["m"]].T, color=CTRL[m][1], lw=1.8, ls=CTRL[m][2])
        ax.scatter(centre[0], centre[1] - R, s=80, facecolor="white", edgecolor="#1f1f1f", lw=2, zorder=6)
        ax.set_title(f"{EXPTS[e][0]}: true trajectories (2 laps, start = open circle)", fontsize=11, loc="left")
        cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
        cb.set_label("soil Kphi, Pa/m (white = loose, grey = packed)", fontsize=8, color="#5c5c5c")
        cb.outline.set_visible(False)
        ax.legend(handles=legend(), loc="upper right", fontsize=8, frameon=True, framealpha=0.9)
        fig.savefig(os.path.join(PLOT_DIR, f"band_{e}_trajectories.png"), dpi=130, bbox_inches="tight")
        plt.close(fig)

        # ---- error vs time ------------------------------------------------------------
        fig, (a0, a1, a2) = plt.subplots(3, 1, figsize=(10, 9), sharex=True, facecolor="white",
                                         gridspec_kw={"height_ratios": [1.6, 2.2, 1], "hspace": 0.14})
        for m in MODES:
            a = rr[m]
            a0.semilogy(a["t"][a["m"]], np.maximum(a["trk"][a["m"]] * 100, 0.05), color=CTRL[m][1],
                        lw=1.6, ls=CTRL[m][2], label=CTRL[m][0])
        a0.set_ylabel("tracking error (cm)\nto timed reference", fontsize=9, color="#5c5c5c")
        a0.set_title(f"{EXPTS[e][0]}: tracking error (top: position vs where it should be now; "
                     f"middle: distance from the path)", fontsize=11, loc="left")
        a0.legend(fontsize=8, frameon=False, loc="center right")
        for m in MODES:
            a = rr[m]
            a1.plot(a["t"][a["m"]], a["cte"][a["m"]] * 100, color=CTRL[m][1], lw=1.6, ls=CTRL[m][2],
                    label=CTRL[m][0])
        a1.axhline(0, color="#9c9c9c", lw=0.8)
        a1.set_ylabel("cross-track error (cm)\n+ = left of path (inside)", fontsize=9, color="#5c5c5c")

        a = rr["knode"]
        a2.plot(a["t"][a["m"]], a["kratio"][a["m"]], color="#1f1f1f", lw=1)
        a2.axhline(1, color="#9c9c9c", lw=0.8, ls=":")
        a2.set_ylabel("Kphi right / left\n(KNODE run)", fontsize=9, color="#5c5c5c")
        a2.set_xlabel("time (s)", fontsize=9, color="#5c5c5c")
        for x in (a0, a1, a2):
            style_axes(x)
        fig.savefig(os.path.join(PLOT_DIR, f"band_{e}_error_vs_time.png"), dpi=130, bbox_inches="tight")
        plt.close(fig)

        # ---- per lap ---------------------------------------------------------------------
        fig, ax = plt.subplots(figsize=(7.5, 4.2), facecolor="white")
        w = 0.26
        for j, m in enumerate(MODES):
            v = [rr[m]["lap1"] * 100, rr[m]["lap2"] * 100]
            bars = ax.bar(np.arange(2) + (j - 1) * w, v, w * 0.92, color=CTRL[m][1], label=CTRL[m][0])
            for b, val in zip(bars, v):
                ax.text(b.get_x() + b.get_width() / 2, val, f"{val:.1f}", ha="center", va="bottom",
                        fontsize=8, color="#1f1f1f")
        ax.set_xticks([0, 1]); ax.set_xticklabels(["lap 1", "lap 2"])
        ax.set_ylabel("RMS cross-track error (cm)", fontsize=9, color="#5c5c5c")
        ax.set_title(f"{EXPTS[e][0]}: error per lap", fontsize=11, loc="left")
        ax.legend(fontsize=8, frameon=False)
        style_axes(ax); ax.grid(axis="x", visible=False)
        fig.savefig(os.path.join(PLOT_DIR, f"band_{e}_per_lap.png"), dpi=130, bbox_inches="tight")
        plt.close(fig)

    # ---- summary bars: RMS tracking and final position error ------------------------------
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.3), facecolor="white")
    for ax, (k, lab) in zip(axs, (("rms_track", "RMS tracking error (cm)"), ("final", "final position error (cm)"))):
        w = 0.26
        for j, m in enumerate(MODES):
            v = [res[e][m][k] * 100 for e in res]
            bars = ax.bar(np.arange(len(res)) + (j - 1) * w, v, w * 0.92, color=CTRL[m][1], label=CTRL[m][0])
            for b, val in zip(bars, v):
                ax.text(b.get_x() + b.get_width() / 2, val, f"{val:.1f}", ha="center", va="bottom",
                        fontsize=8, color="#1f1f1f")
        ax.set_xticks(range(len(res))); ax.set_xticklabels([EXPTS[e][0].split(":")[0] for e in res])
        ax.set_title(lab, fontsize=11, loc="left")
        style_axes(ax); ax.grid(axis="x", visible=False)
    axs[0].legend(fontsize=8, frameon=False)
    fig.suptitle(f"Band-map circles (R {R} m, 2 laps, v_ref 0.2 m/s)", x=0.02, ha="left",
                 fontsize=12, fontweight="bold")
    fig.savefig(os.path.join(PLOT_DIR, "band_summary.png"), dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(f"\nwrote {PLOT_DIR}/band_*.png and band_summary.md")


if __name__ == "__main__":
    main()
