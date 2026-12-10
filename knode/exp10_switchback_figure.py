"""Exp10 switchback: trajectories on the patch map + tracking error vs time, and a summary table.
Usage: ~/knode-venv/bin/python -m knode.exp10_switchback_figure [--path switchback_s42] [--tag n1_adis16470_s42]"""
import argparse, os, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from knode import data
from knode.exp10_figures import MODES, PATCH, analyse
from knode.shape_figures import draw_map, load_map, style_axes
from knode.compare import PLOT_DIR

ap = argparse.ArgumentParser()
ap.add_argument("--path", default="switchback_s42", help="path name in maps/paths/")
ap.add_argument("--tag", default="n1_adis16470_s42")
a = ap.parse_args()
rid = a.path
V = 0.28
R = {}
for m in MODES:
    f = os.path.join(data.LOGS_DIR, f"exp10_{m}_{rid}_{PATCH}_{rid}_{a.tag}.csv")
    log = os.path.join(data.LOGS_DIR, "run_logs", f"exp10_{m}_{rid}_{a.tag}.log")
    if not (os.path.exists(f) and os.path.exists(log) and "Done (" in open(log).read()):
        continue
    r = data.load_run(f)
    R[m] = (r, analyse(r, V, None))
if not R:
    raise SystemExit("no finished switchback runs")
r0 = next(iter(R.values()))[0]
ref = np.c_[r0.cols["ref_x"], r0.cols["ref_y"]]
# hairpin intervals: reference heading turns faster than 0.22 rad/s averaged over 1 s
# (hairpins ~0.3 rad/s, snaking legs <= ~0.15 rad/s); raw per-sample heading is too jumpy
hd = np.unwrap(r0.cols["ref_heading"]); t0 = r0.t
w = max(1, int(round(0.5 / np.median(np.diff(t0)))))
rate = np.zeros_like(hd)
rate[w:-w] = (hd[2 * w:] - hd[:-2 * w]) / (t0[2 * w:] - t0[:-2 * w])
turning = np.abs(rate) > 0.22

xs, ys, kphi = load_map(PATCH)
norm = LogNorm(data.MAP_REMAP["soft"], data.MAP_REMAP["packed"])
allxy = np.vstack([ref] + [R[m][1]["xy"] for m in R])
lo, hi = allxy.min(0) - 0.3, allxy.max(0) + 0.3
noise = "realistic sensor noise" if a.tag.startswith("n1") else "noise-free sensing"

fig = plt.figure(figsize=(11, 14), facecolor="white")
gs = fig.add_gridspec(2, 1, height_ratios=[2.2, 1], hspace=0.15)
ax = fig.add_subplot(gs[0])
im = draw_map(ax, xs, ys, kphi, (lo[0], hi[0], lo[1], hi[1]), norm)
ax.plot(*ref.T, color="#1f1f1f", lw=1.3, ls=(0, (1, 1)))
for m in R:
    an = R[m][1]
    ax.plot(*an["xy"][an["m"]].T, color=MODES[m][1], lw=2, ls=MODES[m][2])
ax.scatter(*ref[0], s=80, facecolor="white", edgecolor="#1f1f1f", lw=2, zorder=6)
ax.annotate("start", ref[0], xytext=(8, -14), textcoords="offset points", fontsize=9)
rows = "\n".join(f"{MODES[m][0].replace(' (baseline)', ''):22s} {100*R[m][1]['rms_track']:5.1f} / {100*R[m][1]['final']:5.1f} / {100*R[m][1]['max_track']:5.1f}"
                 for m in R)
ax.text(0.99, 0.01, "RMS / final / max error (cm)\n" + rows, transform=ax.transAxes, fontsize=8.5, family="monospace",
        ha="right", va="bottom", bbox=dict(facecolor="white", edgecolor="#cccccc", alpha=0.92))
handles = [Line2D([], [], color="#1f1f1f", lw=1.3, ls=(0, (1, 1)), label="reference")] + \
    [Line2D([], [], color=MODES[m][1], lw=2, ls=MODES[m][2], label=MODES[m][0]) for m in R]
ax.legend(handles=handles, loc="upper left", fontsize=9, framealpha=0.92, edgecolor="#cccccc")
ax.set_xlabel("x (m)", fontsize=9, color="#5c5c5c"); ax.set_ylabel("y (m)", fontsize=9, color="#5c5c5c")
cb = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
cb.set_label("soil Kphi, Pa/m (white = loose, grey = packed)", fontsize=9, color="#5c5c5c"); cb.outline.set_visible(False)
L = np.hypot(*np.diff(ref, axis=0).T).sum()
ax.set_title(f"Exp10 switchback ({L:.0f} m, v_ref {V} m/s) on the random patch map, {noise}: true trajectories",
             fontsize=12, loc="left")

a1 = fig.add_subplot(gs[1])
ymax = max(100 * max(R[m][1]["trk"][R[m][1]["m"]].max() for m in R) * 1.1, 10)
a1.fill_between(t0, 0, ymax, where=turning, color="#e8e8e8", lw=0, step="mid")
for m in R:
    an = R[m][1]
    a1.plot(an["t"][an["m"]], an["trk"][an["m"]] * 100, color=MODES[m][1], lw=1.5, ls=MODES[m][2])
a1.set_ylim(0, ymax); a1.set_xlim(0, t0[-1])
a1.set_xlabel("time (s)", fontsize=9, color="#5c5c5c")
a1.set_ylabel("tracking error (cm)\ntrue pose vs timed reference", fontsize=9, color="#5c5c5c")
a1.legend(handles=[Patch(color="#e8e8e8", label="reference in a hairpin turn")], loc="upper left", fontsize=8, frameon=False)
a1.set_title("Tracking error over time", fontsize=11, loc="left")
style_axes(a1)

out = os.path.join(PLOT_DIR, f"exp10_{rid}_{a.tag}.png")
fig.savefig(out, dpi=120, bbox_inches="tight"); print(out)

# summary: whole run, straight-ish legs, and hairpins separately
def seg(an, mask):
    k = an["m"] & mask[: len(an["t"])]
    return 100 * np.sqrt(np.mean(an["trk"][k] ** 2)) if k.any() else float("nan")
md = [f"# Exp10 switchback {rid}, {a.tag}\n", f"Path {L:.1f} m, v_ref {V} m/s, scored from 4 s. Errors in cm.\n",
      "| controller | RMS | final | max | RMS on legs | RMS in hairpins | RMS vs estimated pose | final estimate drift |", "|---|---|---|---|---|---|---|---|"]
for m in R:
    an = R[m][1]
    md.append(f"| {MODES[m][0]} | {100*an['rms_track']:.1f} | {100*an['final']:.1f} | {100*an['max_track']:.1f} | "
              f"{seg(an, ~turning):.1f} | {seg(an, turning):.1f} | {100*an['rms_est']:.1f} | {100*an['drift_end']:.1f} |")
mdp = out.replace(".png", ".md")
open(mdp, "w").write("\n".join(md) + "\n"); print("\n".join(md))
