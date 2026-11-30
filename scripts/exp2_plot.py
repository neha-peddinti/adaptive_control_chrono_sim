#!/usr/bin/env python3
"""
Experiment 2 — Sinkage asymmetry vs soil softness (Kphi sweep).

Two modes:
  Single run:  python3 plot_exp2.py --log path/to/exp2_kphi8000.csv
               Shows a detailed per-run dashboard.

  Comparison:  python3 plot_exp2.py --compare
               Globs all exp2_kphi*.csv in the default logs dir and overlays
               sinkage asymmetry curves, one per Kphi value.

Requires X11 forwarding for interactive display: ssh -Y username@vm-ip
"""

import matplotlib
matplotlib.use('TkAgg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.cm as cm
import pandas as pd
import numpy as np
import glob
import os
import argparse
from datetime import datetime

PKG_DIR   = os.environ.get("CHRONO_SIM_PKG_DIR",
                           os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
LOGS_DIR  = os.path.join(PKG_DIR, "data_collection/logs")
PLOTS_DIR = os.path.join(PKG_DIR, "data_collection/plots")

WHEEL_LABELS = ['FL(0)', 'FR(1)', 'RL(2)', 'RR(3)']
WHEEL_COLORS = ['blue', 'red', 'cyan', 'orange']

START_X, START_Y = 0.0, 0.0
GOAL_X,  GOAL_Y  = -3.0, 0.0

# Rolling average window (in log steps, log interval = 0.1s)
# 15 steps = 1.5s of smoothing — adjust up for smoother, down to preserve peaks
SMOOTH_WINDOW = 15


def smooth(series, window=15):
    """Apply a centered rolling average. Edges use available data (min_periods=1)."""
    return series.rolling(window=window, center=True, min_periods=1).mean()


def load_csv(path):
    try:
        return pd.read_csv(path)
    except Exception as e:
        print(f"Warning: could not load {path}: {e}")
        return None


# =============================================================================
# Single-run dashboard
# =============================================================================

def plot_trajectory(df, title="Trajectory"):
    kphi = df['kphi'].iloc[0]

    fig, ax = plt.subplots(figsize=(8, 8))
    fig.suptitle(f"{title} | Kphi = {kphi:.0f}", fontsize=12)

    px, py = df['pos_x'], df['pos_y']

    ax.plot(px, py, 'k-', linewidth=2, label='actual')

    ax.plot(START_X, START_Y, 'gs', markersize=10, label='start')
    ax.plot(GOAL_X,  GOAL_Y,  'r*', markersize=14, label='goal')

    if len(px) > 0:
        ax.plot(px.iloc[-1], py.iloc[-1], 'ko', markersize=8, label='final')

    ax.plot([START_X, GOAL_X], [START_Y, GOAL_Y],
            'g--', linewidth=1.5, alpha=0.6, label='direct')

    ax.set_title("Robot Trajectory")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.set_aspect('equal')
    ax.set_xlim(-8.5, 1.5)
    ax.set_ylim(-3.0, 3.0)
    ax.grid(True, alpha=0.3)
    ax.legend()
    plt.show()


def plot_single(df, title="Exp2: Sinkage vs Kphi"):
    kphi = df['kphi'].iloc[0]
    fig = plt.figure(figsize=(16, 8))
    fig.suptitle(f"{title}  |  Kphi = {kphi:.0f} Pa/m^n", fontsize=13)

    gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.45, wspace=0.35,
                           top=0.93, bottom=0.08)

    ax_sink    = fig.add_subplot(gs[0, :2])
    ax_asym    = fig.add_subplot(gs[0,  2])
    ax_torque  = fig.add_subplot(gs[1,  0])
    ax_vel     = fig.add_subplot(gs[1,  1])
    ax_heading = fig.add_subplot(gs[1,  2])

    t       = df['time_s']
    heading = df['heading_rad']
    asym    = df['sinkage_asymmetry']
    cmd_v   = df['cmd_v']
    act_v   = df['speed']
    cmd_w   = df['cmd_omega']
    act_w   = df['yaw_rate']

    # --- Per-wheel sinkage (smoothed) ---
    ax_sink.set_title(f"Per-Wheel Sinkage")
    ax_sink.set_xlabel("time (s)")
    ax_sink.set_ylabel("m")
    for i, (lbl, col) in enumerate(zip(WHEEL_LABELS, WHEEL_COLORS)):
        ax_sink.plot(t, smooth(df[f'w{i}_sinkage']),
                     color=col, linewidth=1.2, label=lbl)
    #ax_sink.plot(t, smooth(df['left_avg_sinkage']),  'b--', linewidth=2.0,
    #             label='left avg (inner)', alpha=0.9)
    #ax_sink.plot(t, smooth(df['right_avg_sinkage']), 'r--', linewidth=2.0,
    #             label='right avg (outer)', alpha=0.9)
    ax_sink.legend(fontsize=7)
    ax_sink.grid(True, alpha=0.3)

    # --- Sinkage asymmetry (smoothed + raw faded) ---
    ax_asym.set_title("Sinkage Asymmetry\n(outer - inner)")
    ax_asym.set_xlabel("time (s)")
    ax_asym.set_ylabel("m")
    #ax_asym.plot(t, asym, color='purple', linewidth=0.5, alpha=0.2,
    #             label='raw')
    ax_asym.plot(t, smooth(asym), color='purple', linewidth=2.0)
    #ax_asym.fill_between(t, smooth(asym), 0, alpha=0.15, color='purple')
    ax_asym.axhline(0, color='k', linestyle='--', alpha=0.4)
    ax_asym.legend(fontsize=7)
    ax_asym.grid(True, alpha=0.3)

    # --- Wheel torque (smoothed + raw faded) ---
    ax_torque.set_title("Wheel Torque")
    ax_torque.set_xlabel("time (s)")
    ax_torque.set_ylabel("Nm")
    for i, (lbl, col) in enumerate(zip(WHEEL_LABELS, WHEEL_COLORS)):
        #ax_torque.plot(t, df[f'w{i}_torque'],
        #               color=col, linewidth=0.4, alpha=0.2)
        ax_torque.plot(t, smooth(df[f'w{i}_torque']),
                       color=col, linewidth=1.5, label=lbl)
    ax_torque.legend(fontsize=7)
    ax_torque.grid(True, alpha=0.3)

    # --- Commanded vs actual velocity (smoothed) ---
    ax_vel.set_title("Linear / Angular Velocity")
    ax_vel.set_xlabel("time (s)")
    ax_vel.set_ylabel("m/s  |  rad/s")
    ax_vel.plot(t, cmd_v,        'b--', linewidth=1.2, label='cmd v')
    ax_vel.plot(t, smooth(act_v), 'b-',  linewidth=1.5, label='act v')
    ax_vel.plot(t, cmd_w,        'r--', linewidth=1.2, label='cmd ω')
    ax_vel.plot(t, smooth(act_w), 'r-',  linewidth=1.5, label='act ω')
    ax_vel.legend(fontsize=7)
    ax_vel.grid(True, alpha=0.3)

    # --- Heading ---
    ax_heading.set_title("Heading (yaw)")
    ax_heading.set_xlabel("time (s)")
    ax_heading.set_ylabel("rad")
    ax_heading.plot(t, heading, color='teal', linewidth=1.5)
    ax_heading.axhline(np.pi / 2.0, color='g', linestyle='--', alpha=0.6,
                       label='start (+Y)')
    ax_heading.axhline(np.pi, color='r', linestyle='--', alpha=0.6,
                       label='goal dir (-X)')
    ax_heading.legend(fontsize=7)
    ax_heading.grid(True, alpha=0.3)

    os.makedirs(PLOTS_DIR, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    save_path = os.path.join(PLOTS_DIR, f"exp2_kphi{kphi:.0f}_{timestamp}.png")
    fig.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"Saved: {save_path}")
    plot_trajectory(df)
    plt.show()


# =============================================================================
# Multi-run comparison
# =============================================================================

def plot_comparison(dfs_by_kphi):
    """Overlay sinkage asymmetry curves for multiple Kphi values."""
    kphis = sorted(dfs_by_kphi.keys())
    n     = len(kphis)
    cmap  = cm.get_cmap('plasma', n)

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle("Experiment 2: Sinkage Asymmetry", fontsize=13)

    ax_asym  = axes[0, 0]
    ax_peak  = axes[0, 1]
    ax_left  = axes[1, 0]
    ax_right = axes[1, 1]

    peak_kphis = []
    peak_asyms = []

    for idx, kphi in enumerate(kphis):
        df    = dfs_by_kphi[kphi]
        color = cmap(idx)
        label = f"Kphi={kphi:.0f}"
        t     = df['time_s']

        ax_asym.plot(t, smooth(df['sinkage_asymmetry']),
                     color=color, linewidth=1.5, label=label)
        ax_left.plot(t, smooth(df['left_avg_sinkage']),
                     color=color, linewidth=1.5, label=label)
        ax_right.plot(t, smooth(df['right_avg_sinkage']),
                      color=color, linewidth=1.5, label=label)

        # Peak asymmetry (mean of top 10% of smoothed signal)
        smoothed = smooth(df['sinkage_asymmetry'])
        sorted_asym = np.sort(smoothed.values)
        peak = float(np.mean(sorted_asym[int(0.9 * len(sorted_asym)):]))
        peak_kphis.append(kphi)
        peak_asyms.append(peak)

    ax_asym.set_title("Sinkage Asymmetry (right − left)")
    ax_asym.set_xlabel("time (s)")
    ax_asym.set_ylabel("m")
    ax_asym.axhline(0, color='k', linestyle='--', alpha=0.4)
    ax_asym.legend(fontsize=7)
    ax_asym.grid(True, alpha=0.3)

    ax_left.set_title("Left (inner) Wheel Avg Sinkage")
    ax_left.set_xlabel("time (s)")
    ax_left.set_ylabel("m")
    ax_left.legend(fontsize=7)
    ax_left.grid(True, alpha=0.3)

    ax_right.set_title("Right (outer) Wheel Avg Sinkage")
    ax_right.set_xlabel("time (s)")
    ax_right.set_ylabel("m")
    ax_right.legend(fontsize=7)
    ax_right.grid(True, alpha=0.3)

    ax_peak.scatter(peak_kphis, peak_asyms, c=range(n), cmap='plasma',
                    s=80, zorder=3)
    ax_peak.plot(peak_kphis, peak_asyms, 'k--', linewidth=1, alpha=0.5)
    for kp, pa in zip(peak_kphis, peak_asyms):
        ax_peak.annotate(f"{kp:.0f}", (kp, pa),
                         textcoords="offset points", xytext=(4, 4), fontsize=8)
    ax_peak.set_title("Peak Sinkage Asymmetry vs Kphi")
    ax_peak.set_xlabel("Kphi (Pa/m^n)")
    ax_peak.set_ylabel("peak asymmetry (m)")
    ax_peak.grid(True, alpha=0.3)

    plt.tight_layout()
    os.makedirs(PLOTS_DIR, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    save_path = os.path.join(PLOTS_DIR, f"exp2_comparison_{timestamp}.png")
    fig.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"Saved: {save_path}")
    plt.show()


# =============================================================================
# Entry point
# =============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Plot Experiment 2 — sinkage vs Kphi")
    parser.add_argument('--log',     default=None,
                        help="Path to a single exp2_kphi*.csv")
    parser.add_argument('--compare', action='store_true',
                        help="Compare all exp2_kphi*.csv in the logs dir")
    parser.add_argument('--smooth',  type=int, default=15,
                        help=f"Rolling average window size (default 15)")
    args = parser.parse_args()

    SMOOTH_WINDOW = args.smooth

    os.makedirs(PLOTS_DIR, exist_ok=True)

    if args.compare:
        pattern = os.path.join(LOGS_DIR, "exp2_kphi*.csv")
        paths   = sorted(glob.glob(pattern))
        if not paths:
            print(f"No files matching: {pattern}")
            return
        print(f"Found {len(paths)} run(s) to compare:")
        dfs = {}
        for p in paths:
            df = load_csv(p)
            if df is not None:
                kphi = float(df['kphi'].iloc[0])
                dfs[kphi] = df
                print(f"  Kphi={kphi:.0f}  rows={len(df)}  {p}")
        if dfs:
            plot_comparison(dfs)
    else:
        log_path = args.log or os.path.join(LOGS_DIR, "exp2_kphi20000.csv")
        if not os.path.exists(log_path):
            print(f"Log not found: {log_path}")
            return
        df = load_csv(log_path)
        if df is not None:
            plot_single(df)


if __name__ == '__main__':
    main()