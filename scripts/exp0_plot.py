"""
Experiment 0 — Straight-line driving on stiff terrain: plotting script.

Reads all exp0_vel*_kphi*.csv files from data_collection/logs/ and produces
a live-updating figure with:
  - Actual vs commanded linear velocity
  - Lateral drift (y position over time)
  - Per-wheel torque
  - Per-wheel sinkage

Refreshes every second so it can run alongside the simulation.

Usage:
    python3 exp0_plot.py              # auto-finds all exp0 CSVs
    python3 exp0_plot.py 1.00 2.00   # only plot specific wheel_vel values
"""

import sys
import os
import glob
import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from matplotlib.animation import FuncAnimation

# ---------------------------------------------------------------------------
# Locate CSV files
# ---------------------------------------------------------------------------

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
LOG_DIR    = os.path.join(SCRIPT_DIR, "..", "data_collection", "logs")

def find_csv_files():
    files = sorted(glob.glob(os.path.join(LOG_DIR, "exp0_vel*_kphi*.csv")))
    if len(sys.argv) > 1:
        keep = set(sys.argv[1:])
        files = [f for f in files
                 if re.search(r"vel([\d.]+)", f) and
                    re.search(r"vel([\d.]+)", f).group(1) in keep]
    return files

csv_files = find_csv_files()
if not csv_files:
    sys.exit(f"No exp0 CSV files found in {LOG_DIR}")

def parse_meta(fpath):
    mv = re.search(r"vel([\d.]+)", os.path.basename(fpath))
    mk = re.search(r"kphi([\d.]+)", os.path.basename(fpath))
    vel  = float(mv.group(1)) if mv else 0.0
    kphi = float(mk.group(1)) if mk else 0.0
    return vel, kphi

all_combos = sorted(set(parse_meta(f) for f in csv_files))
n = max(len(all_combos), 1)
color_map = {combo: cm.viridis(i / (n - 1) if n > 1 else 0.5)
             for i, combo in enumerate(all_combos)}

# ---------------------------------------------------------------------------
# Build figure
# ---------------------------------------------------------------------------

fig, axes = plt.subplots(2, 2, figsize=(13, 8))
fig.suptitle("Experiment 0: Straight Line", fontsize=13)

ax_vel    = axes[0, 0]
ax_drift  = axes[0, 1]
ax_torque = axes[1, 0]
ax_sink   = axes[1, 1]

def _style(ax, title, xlabel, ylabel, hline=False):
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(True, alpha=0.3)
    if hline:
        ax.axhline(0, color="k", lw=0.8, ls="--")

_style(ax_vel,    "Linear velocity: commanded vs actual", "Time (s)",   "v (m/s)")
_style(ax_drift,  "Lateral drift",                        "x (m)",      "y (m)",   hline=True)
_style(ax_torque, "Wheel torques",                        "Time (s)",   "Torque (Nm)")
_style(ax_sink,   "Wheel sinkage",                        "Time (s)",   "Sinkage (mm)")

fig.tight_layout()

# ---------------------------------------------------------------------------
# Draw function
# ---------------------------------------------------------------------------

def draw(_frame):
    datasets = []
    for fpath in find_csv_files():
        vel, kphi = parse_meta(fpath)
        try:
            df = pd.read_csv(fpath)
        except Exception:
            continue
        if df.empty:
            continue
        datasets.append((vel, kphi, df))

    datasets.sort(key=lambda x: x[0])
    if not datasets:
        return

    for ax in axes.flat:
        ax.cla()
        ax.grid(True, alpha=0.3)

    _style(ax_vel,    "Linear velocity: commanded vs actual", "Time (s)",   "v (m/s)")
    _style(ax_drift,  "Lateral drift",                        "x (m)",      "y (m)",   hline=True)
    _style(ax_torque, "Wheel torques",                        "Time (s)",   "Torque (Nm)")
    _style(ax_sink,   "Wheel sinkage",                        "Time (s)",   "Sinkage (mm)")

    drawn_cmd = set()

    for vel, kphi, df in datasets:
        color = color_map.get((vel, kphi), "gray")
        label = f"vel={vel:.2f} kphi={kphi:.0f}"
        t = df["time_s"]

        # Commanded velocity -- draw once per unique cmd value as a dashed line
        cmd_v = df["cmd_linear_vel"].iloc[0]
        if cmd_v not in drawn_cmd:
            ax_vel.axhline(cmd_v, color="k", lw=1.0, ls="--",
                           label=f"cmd={cmd_v:.3f} m/s")
            drawn_cmd.add(cmd_v)
        ax_vel.plot(t, df["actual_linear_vel"], color=color, lw=1.5, label=label)

        # Lateral drift: y vs x  (ideal is y=0)
        ax_drift.plot(df["pos_x"], df["pos_y"], color=color, lw=1.5, label=label)

        # Per-wheel torques
        for i, ls in enumerate(["-", "--", "-.", ":"]):
            ax_torque.plot(t, df[f"w{i}_torque"], color=color, lw=1.2,
                           ls=ls, label=f"{label} w{i}" if i == 0 else f"_w{i}")

        # Per-wheel sinkage (mm)
        for i, ls in enumerate(["-", "--", "-.", ":"]):
            ax_sink.plot(t, df[f"w{i}_sinkage"] * 1e3, color=color, lw=1.2,
                         ls=ls, label=f"{label} w{i}" if i == 0 else f"_w{i}")

    for ax in axes.flat:
        ax.legend(fontsize=7, loc="best")

    fig.tight_layout()
    fig.canvas.draw_idle()

# ---------------------------------------------------------------------------
# Animate
# ---------------------------------------------------------------------------

anim = FuncAnimation(fig, draw, interval=1000, cache_frame_data=False)
plt.show()
