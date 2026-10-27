"""
Experiment 1 — Geometry-induced sinkage asymmetry: plotting script.

Reads all exp1_kphi*_R*.csv files from data_collection/logs/ and produces:
  Figure 1: Trajectories vs ideal circle (main result)
  Figure 2: Diagnostic panels (sinkage, torque differential, velocity errors)

The plots refresh every second so you can watch them build while the
simulation is still running.

Usage:
    python3 exp1_plot.py              # auto-finds all exp1 CSVs
    python3 exp1_plot.py 2000 8000    # only plot specific kphi values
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
    files = sorted(glob.glob(os.path.join(LOG_DIR, "exp1_kphi*_R*.csv")))
    if len(sys.argv) > 1:
        keep = set(sys.argv[1:])
        files = [f for f in files
                 if re.search(r"kphi(\d+)", f) and
                    re.search(r"kphi(\d+)", f).group(1) in keep]
    return files

csv_files = find_csv_files()
if not csv_files:
    sys.exit(f"No exp1 CSV files found in {LOG_DIR}")

# ---------------------------------------------------------------------------
# Color palette — assigned once by sorted kphi so colors stay stable
# ---------------------------------------------------------------------------

def parse_kphi(fpath):
    m = re.search(r"kphi([\d.]+)", os.path.basename(fpath))
    return float(m.group(1)) if m else 0.0

all_kphis  = sorted(set(parse_kphi(f) for f in csv_files))
n_colors   = max(len(all_kphis), 1)
color_map  = {k: cm.plasma(i / (n_colors - 1) if n_colors > 1 else 0.5)
              for i, k in enumerate(all_kphis)}

# ---------------------------------------------------------------------------
# Build figures and axes (done once)
# ---------------------------------------------------------------------------

fig1, axes1 = plt.subplots(1, 2, figsize=(14, 6))
fig1.suptitle("Exp 1 -- Geometry-induced sinkage asymmetry\n"
              "Actual vs commanded trajectory", fontsize=13)
ax_traj, ax_err = axes1

fig2, axes2 = plt.subplots(2, 3, figsize=(18, 9))
fig2.suptitle("Exp 1 -- Diagnostic signals", fontsize=13)
ax_sink_inner = axes2[0, 0]
ax_sink_outer = axes2[0, 1]
ax_sink_diff  = axes2[0, 2]
ax_torq_diff  = axes2[1, 0]
ax_lin_vel    = axes2[1, 1]
ax_ang_vel    = axes2[1, 2]

def _style(ax, title, xlabel, ylabel, hline=False):
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(True, alpha=0.3)
    if hline:
        ax.axhline(0, color="k", lw=0.8, ls="--")

_style(ax_traj,       "Trajectory",                        "x (m)",          "y (m)")
_style(ax_err,        "Deviation from ideal circle",       "Arc length (m)", "Trajectory error (m)")
_style(ax_sink_inner, "Inner wheel sinkage (avg left)",    "Arc length (m)", "Sinkage (mm)")
_style(ax_sink_outer, "Outer wheel sinkage (avg right)",   "Arc length (m)", "Sinkage (mm)")
_style(ax_sink_diff,  "Sinkage asymmetry (inner − outer)", "Arc length (m)", "Δ Sinkage (mm)",  hline=True)
_style(ax_torq_diff,  "Torque asymmetry |inner| − |outer|","Arc length (m)", "ΔTorque (Nm)",    hline=True)
_style(ax_lin_vel,    "Linear velocity error (actual − cmd)","Arc length (m)","Δv (m/s)",       hline=True)
_style(ax_ang_vel,    "Angular velocity error (actual − cmd)","Arc length (m)","Δω (rad/s)",    hline=True)

ax_traj.set_aspect("equal")

for fig in (fig1, fig2):
    fig.tight_layout()

# ---------------------------------------------------------------------------
# Draw function — called every second
# ---------------------------------------------------------------------------

def draw(_frame):
    # Re-read all CSV files so in-progress runs show new rows
    datasets = []
    for fpath in find_csv_files():
        m = re.search(r"kphi([\d.]+)_R([\d.]+)", os.path.basename(fpath))
        if not m:
            continue
        kphi   = float(m.group(1))
        radius = float(m.group(2).rstrip('.'))
        try:
            df = pd.read_csv(fpath)
        except Exception:
            continue
        if df.empty:
            continue
        datasets.append((kphi, radius, df))

    datasets.sort(key=lambda x: x[0])
    if not datasets:
        return

    # Clear all axes before redrawing
    for ax in [ax_traj, ax_err,
               ax_sink_inner, ax_sink_outer, ax_sink_diff,
               ax_torq_diff, ax_lin_vel, ax_ang_vel]:
        ax.cla()
        ax.grid(True, alpha=0.3)

    # Re-apply static formatting that cla() removes
    _style(ax_traj,       "Trajectory",                        "x (m)",          "y (m)")
    _style(ax_err,        "Deviation from ideal circle",       "Arc length (m)", "Trajectory error (m)")
    _style(ax_sink_inner, "Inner wheel sinkage (avg left)",    "Arc length (m)", "Sinkage (mm)")
    _style(ax_sink_outer, "Outer wheel sinkage (avg right)",   "Arc length (m)", "Sinkage (mm)")
    _style(ax_sink_diff,  "Sinkage asymmetry (inner − outer)", "Arc length (m)", "Δ Sinkage (mm)",  hline=True)
    _style(ax_torq_diff,  "Torque asymmetry |inner| − |outer|","Arc length (m)", "ΔTorque (Nm)",    hline=True)
    _style(ax_lin_vel,    "Linear velocity error (actual − cmd)","Arc length (m)","Δv (m/s)",       hline=True)
    _style(ax_ang_vel,    "Angular velocity error (actual − cmd)","Arc length (m)","Δω (rad/s)",    hline=True)
    ax_traj.set_aspect("equal")

    # Draw ideal circle (use first dataset's radius)
    ref_radius = datasets[0][1]
    theta = np.linspace(0, 2 * np.pi, 500)
    ax_traj.plot(ref_radius * np.cos(theta), ref_radius * np.sin(theta),
                 "k--", lw=1.2, label="Ideal (rigid terrain)")

    for kphi, radius, df in datasets:
        color = color_map.get(kphi, "gray")
        label = f"Kphi={kphi:.0f}"
        s     = df["arc_length"]

        ax_traj.plot(df["pos_x"], df["pos_y"], color=color, lw=1.8, label=label)
        ax_traj.plot(df["pos_x"].iloc[0], df["pos_y"].iloc[0], "o",
                     color=color, ms=5)

        ax_err.plot(s, df["trajectory_error"], color=color, lw=1.5, label=label)

        inner_sink = (df["w0_sinkage"] + df["w2_sinkage"]) / 2.0
        outer_sink = (df["w1_sinkage"] + df["w3_sinkage"]) / 2.0
        ax_sink_inner.plot(s, inner_sink * 1e3, color=color, lw=1.5, label=label)
        ax_sink_outer.plot(s, outer_sink * 1e3, color=color, lw=1.5, label=label)
        ax_sink_diff.plot(s,  (inner_sink - outer_sink) * 1e3,
                          color=color, lw=1.5, label=label)

        inner_torq = (df["w0_torque"].abs() + df["w2_torque"].abs()) / 2.0
        outer_torq = (df["w1_torque"].abs() + df["w3_torque"].abs()) / 2.0
        ax_torq_diff.plot(s, inner_torq - outer_torq, color=color, lw=1.5, label=label)

        ax_lin_vel.plot(s, df["actual_linear_vel"] - df["cmd_linear_vel"],
                        color=color, lw=1.5, label=label)
        ax_ang_vel.plot(s, df["actual_angular_vel"] - df["cmd_angular_vel"],
                        color=color, lw=1.5, label=label)

    for ax in [ax_traj, ax_err, ax_sink_inner, ax_sink_outer, ax_sink_diff,
               ax_torq_diff, ax_lin_vel, ax_ang_vel]:
        ax.legend(fontsize=8, loc="best")

    for fig in (fig1, fig2):
        fig.tight_layout()
        fig.canvas.draw_idle()

# ---------------------------------------------------------------------------
# Animate — interval in ms
# ---------------------------------------------------------------------------

anim1 = FuncAnimation(fig1, draw, interval=1000, cache_frame_data=False)
anim2 = FuncAnimation(fig2, draw, interval=1000, cache_frame_data=False)

plt.show()
