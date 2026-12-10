"""Exp10 figure-8: realistic noise vs noise-free side by side. Usage: ~/knode-venv/bin/python -m knode.exp10_fig8_pair"""
import os, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from matplotlib.lines import Line2D
from knode import data
from knode.exp10_figures import MODES, PATCH, analyse
from knode.shape_figures import draw_map, load_map, style_axes
from knode.compare import PLOT_DIR
xs, ys, kphi = load_map(PATCH)
norm = LogNorm(data.MAP_REMAP["soft"], data.MAP_REMAP["packed"])
tags = [("n1_adis16470_s42", "Realistic sensor noise"), ("n0_adis16470_s42", "Noise-free sensing")]
R = {}
for tag, _ in tags:
    R[tag] = {}
    for m in MODES:
        r = data.load_run(os.path.join(data.LOGS_DIR, f"exp10_{m}_figure8_{PATCH}_fig8_{tag}.csv"))
        R[tag][m] = (r, analyse(r, 0.28, None))
ref = np.c_[R[tags[0][0]]["base"][0].cols["ref_x"], R[tags[0][0]]["base"][0].cols["ref_y"]]
allxy = np.vstack([ref] + [R[t][m][1]["xy"] for t, _ in tags for m in MODES])
lo, hi = allxy.min(0) - 0.4, allxy.max(0) + 0.4
fig = plt.figure(figsize=(15, 11), facecolor="white")
gs = fig.add_gridspec(2, 2, height_ratios=[1.55, 1], hspace=0.22, wspace=0.12)
for j, (tag, title) in enumerate(tags):
    ax = fig.add_subplot(gs[0, j])
    im = draw_map(ax, xs, ys, kphi, (lo[0], hi[0], lo[1], hi[1]), norm)
    ax.plot(*ref.T, color="#1f1f1f", lw=1.3, ls=(0, (1, 1)))
    for m in MODES:
        a = R[tag][m][1]
        ax.plot(*a["xy"][a["m"]].T, color=MODES[m][1], lw=1.8, ls=MODES[m][2])
    ax.scatter(*ref[0], s=80, facecolor="white", edgecolor="#1f1f1f", lw=2, zorder=6)
    rows = "\n".join(f"{MODES[m][0].replace(' (baseline)', ''):22s} {100*R[tag][m][1]['rms_track']:5.1f} / {100*R[tag][m][1]['final']:5.1f}" for m in MODES)
    ax.text(0.98, 0.02, "RMS / final error (cm)\n" + rows, transform=ax.transAxes, fontsize=8, family="monospace", ha="right",
            va="bottom", bbox=dict(facecolor="white", edgecolor="#cccccc", alpha=0.92))
    ax.set_title(f"{title}: true trajectories", fontsize=12, loc="left")
    a1 = fig.add_subplot(gs[1, j])
    for m in MODES:
        a = R[tag][m][1]
        a1.plot(a["t"][a["m"]], a["trk"][a["m"]] * 100, color=MODES[m][1], lw=1.5, ls=MODES[m][2])
    a1.set_ylim(0, 45); a1.set_xlabel("time (s)", fontsize=9, color="#5c5c5c")
    a1.set_ylabel("tracking error (cm)\ntrue pose vs timed reference", fontsize=9, color="#5c5c5c")
    a1.set_title(f"{title}: tracking error (pure pursuit only exceeds the axis)", fontsize=10, loc="left")
    style_axes(a1)
handles = [Line2D([], [], color="#1f1f1f", lw=1.3, ls=(0, (1, 1)), label="reference")] + \
    [Line2D([], [], color=MODES[m][1], lw=2, ls=MODES[m][2], label=MODES[m][0]) for m in MODES]
fig.legend(handles=handles, loc="upper center", ncol=5, fontsize=9, frameon=False, bbox_to_anchor=(0.5, 0.955))
fig.suptitle("Exp10 figure-8 on the random patch map (R 1.0 m, v_ref 0.28 m/s, 50 s): same controller, different corrector models",
             x=0.02, ha="left", fontsize=13, fontweight="bold", y=0.985)
out = os.path.join(PLOT_DIR, "exp10_fig8_noise_vs_noisefree.png")
fig.savefig(out, dpi=120, bbox_inches="tight"); print(out)
