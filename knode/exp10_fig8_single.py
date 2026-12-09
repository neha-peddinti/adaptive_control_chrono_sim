"""Exp10 figure-8: one panel, true trajectories on the stiffness map.
Usage: ~/knode-venv/bin/python -m knode.exp10_fig8_single [--tag n1_adis16470_s42]"""
import argparse, os, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from matplotlib.lines import Line2D
from knode import data
from knode.exp10_figures import MODES, PATCH, analyse
from knode.shape_figures import draw_map, load_map
from knode.compare import PLOT_DIR

p = argparse.ArgumentParser()
p.add_argument("--tag", default="n1_adis16470_s42")
tag = p.parse_args().tag
xs, ys, kphi = load_map(PATCH)
norm = LogNorm(data.MAP_REMAP["soft"], data.MAP_REMAP["packed"])
R = {}
for m in MODES:
    r = data.load_run(os.path.join(data.LOGS_DIR, f"exp10_{m}_figure8_{PATCH}_fig8_{tag}.csv"))
    R[m] = analyse(r, 0.28, None)
    if m == "base":
        ref = np.c_[r.cols["ref_x"], r.cols["ref_y"]]
allxy = np.vstack([ref] + [R[m]["xy"] for m in MODES])
lo, hi = allxy.min(0) - 0.3, allxy.max(0) + 0.3

fig, ax = plt.subplots(figsize=(9, 8), facecolor="white")
im = draw_map(ax, xs, ys, kphi, (lo[0], hi[0], lo[1], hi[1]), norm)
ax.plot(*ref.T, color="#1f1f1f", lw=1.3, ls=(0, (1, 1)))
for m in MODES:
    a = R[m]
    ax.plot(*a["xy"][a["m"]].T, color=MODES[m][1], lw=2, ls=MODES[m][2])
ax.scatter(*ref[0], s=80, facecolor="white", edgecolor="#1f1f1f", lw=2, zorder=6)
handles = [Line2D([], [], color="#1f1f1f", lw=1.3, ls=(0, (1, 1)), label="reference")] + \
    [Line2D([], [], color=MODES[m][1], lw=2, ls=MODES[m][2], label=MODES[m][0]) for m in MODES]
ax.legend(handles=handles, loc="upper left", fontsize=9, framealpha=0.92, edgecolor="#cccccc")
ax.set_xlabel("x (m)", fontsize=9, color="#5c5c5c"); ax.set_ylabel("y (m)", fontsize=9, color="#5c5c5c")
cb = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
cb.set_label("soil Kphi, Pa/m (white = loose, grey = packed)", fontsize=9, color="#5c5c5c")
cb.outline.set_visible(False)
label = "realistic sensor noise" if tag.startswith("n1") else "noise-free sensing"
ax.set_title(f"Exp10 figure-8 on the random patch map ({label})", fontsize=12, loc="left")
out = os.path.join(PLOT_DIR, f"exp10_fig8_trajectory_{tag}.png")
fig.savefig(out, dpi=130, bbox_inches="tight"); print(out)
