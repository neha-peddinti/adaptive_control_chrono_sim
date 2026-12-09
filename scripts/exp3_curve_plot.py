#!/usr/bin/env python3
"""
Experiment 3 (curve) — Trajectory error on alternating stiffness terrain,
S-curve reference path (two semicircles, radius 0.75 m).

  Arc 1: center=(0.75, 0), (0,0) -> over +Y -> (1.5, 0)  [right turn]
  Arc 2: center=(2.25, 0), (1.5,0) -> under -Y -> (3.0, 0) [left turn]

Modes:
  Single run:  python3 exp3_curve_plot.py --log path/to/exp3curve_kphi50000_5000_bw1.0.csv
  Comparison:  python3 exp3_curve_plot.py --compare
  Motivation:  python3 exp3_curve_plot.py --motivate [--log path/to/csv]
  Live:        python3 exp3_curve_plot.py --live [--log path/to/csv]

Requires X11 forwarding for interactive display: ssh -Y username@vm-ip
"""

import matplotlib
matplotlib.use('TkAgg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.cm as cm
import matplotlib.animation as animation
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


# Turn detection threshold
TURN_OMEGA_THRESH = 0.1   # rad/s

# RMA window (matches adaptation_module spec: 20 steps @ 0.1s = 2s)
# Windows are in SECONDS so plots don't depend on the logging rate
RMA_WINDOW_S = 2.0    # s  (was 20 rows at 10 Hz)
MAX_LAG_S    = 15.0   # s  (was 150 rows at 10 Hz)


def log_dt(df):
    """Median logging interval of a run (s)."""
    return float(np.median(np.diff(df['time_s'].values)))


def steps(df, seconds):
    """Number of log rows spanning `seconds`."""
    return max(1, int(round(seconds / log_dt(df))))


def load_csv(path):
    try:
        return pd.read_csv(path)
    except Exception as e:
        print(f"Warning: could not load {path}: {e}")
        return None


def run_label(df):
    """Short label from run parameters."""
    hi  = df['kphi_high'].iloc[0]
    lo  = df['kphi_low'].iloc[0]
    bw  = df['band_width'].iloc[0]
    if abs(hi - lo) < 1.0:
        return f"uniform Kphi={hi:.0f}"
    return f"hi={hi:.0f}/lo={lo:.0f} bw={bw:.1f}m"


def save_fig(fig, prefix, df=None):
    """Save figure to PLOTS_DIR with a timestamped filename."""
    os.makedirs(PLOTS_DIR, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    if df is not None:
        hi = df['kphi_high'].iloc[0]
        lo = df['kphi_low'].iloc[0]
        bw = df['band_width'].iloc[0]
        fname = f"{prefix}_kphi{hi:.0f}_{lo:.0f}_bw{bw:.1f}_{ts}.png"
    else:
        fname = f"{prefix}_{ts}.png"
    path = os.path.join(PLOTS_DIR, fname)
    fig.savefig(path, dpi=150, bbox_inches='tight')
    print(f"Saved: {path}")
    return path


def draw_band_shading(ax, df, alpha=0.08):
    """
    Shade time-axis plots by the stiffness band under the rover at each moment.
    Uses band_idx (even=stiff/blue, odd=soft/tan). Consecutive rows in the
    same band are merged into one span, so the shading reflects the rover's
    actual X position over time including non-monotonic arc motion.
    """
    if 'band_idx' not in df.columns:
        return
    t      = df['time_s'].values
    bands  = df['band_idx'].values
    kphi_h = df['kphi_high'].iloc[0]
    kphi_l = df['kphi_low'].iloc[0]
    if abs(kphi_h - kphi_l) < 1.0:
        return

    i = 0
    first_stiff = True
    first_soft  = True
    while i < len(t) - 1:
        b = bands[i]
        j = i + 1
        while j < len(t) and bands[j] == b:
            j += 1
        is_high = (b % 2 == 0)
        color = 'steelblue' if is_high else 'sandybrown'
        label = None
        if is_high and first_stiff:
            label = f'stiff (Kφ={kphi_h:.0f})'
            first_stiff = False
        elif not is_high and first_soft:
            label = f'soft (Kφ={kphi_l:.0f})'
            first_soft = False
        ax.axvspan(t[i], t[min(j, len(t) - 1)], color=color, alpha=alpha,
                   linewidth=0, label=label)
        i = j


def draw_band_transitions(ax, df, alpha=0.7):
    """Draw vertical dashed lines when band_idx changes."""
    if 'band_idx' not in df.columns:
        return
    t      = df['time_s'].values
    bands  = df['band_idx'].values
    kphi_h = df['kphi_high'].iloc[0]
    kphi_l = df['kphi_low'].iloc[0]
    if abs(kphi_h - kphi_l) < 1.0:
        return

    first = True
    for i in range(1, len(bands)):
        if bands[i] != bands[i - 1]:
            ax.axvline(t[i], color='gray', linestyle=':', linewidth=1.2,
                       alpha=alpha, label='band transition' if first else None)
            first = False


# S-curve geometry (must match exp3_alternating_stiffness_curve.cpp)
ARC1_CENTER = (0.75, 0.0)
ARC2_CENTER = (2.25, 0.0)
ARC_RADIUS  = 0.75   # m
ARC_STEPS   = 360    # points per arc for smooth drawing

# Key points for markers
S_START = (0.0, 0.0)
S_MID   = (1.5, 0.0)
S_END   = (3.0, 0.0)


def build_reference_arc(center, radius, angle_start, angle_end, n=ARC_STEPS):
    """Return (xs, ys) arrays for an arc from angle_start to angle_end."""
    angles = np.linspace(angle_start, angle_end, n)
    xs = center[0] + radius * np.cos(angles)
    ys = center[1] + radius * np.sin(angles)
    return xs, ys


def reference_path_xy():
    """Full S-curve as (xs, ys): arc1 over +Y then arc2 under -Y."""
    # Arc 1: angle pi -> 0  (top semicircle, y >= 0)
    x1, y1 = build_reference_arc(ARC1_CENTER, ARC_RADIUS, np.pi, 0.0)
    # Arc 2: angle pi -> 2*pi  (bottom semicircle, y <= 0)
    x2, y2 = build_reference_arc(ARC2_CENTER, ARC_RADIUS, np.pi, 2 * np.pi)
    return np.concatenate([x1, x2]), np.concatenate([y1, y2])


def draw_xy_band_shading(ax, df, y_min, y_max, alpha=0.18):
    """
    Shade vertical bands in XY space reflecting terrain stiffness.
    Blue = stiff (high Kphi), tan = soft (low Kphi).
    """
    kphi_h = df['kphi_high'].iloc[0]
    kphi_l = df['kphi_low'].iloc[0]
    bw     = df['band_width'].iloc[0]
    if abs(kphi_h - kphi_l) < 1.0:
        return

    x_min = df['pos_x'].min() - bw
    x_max = df['pos_x'].max() + bw
    band_start_idx = int(np.floor(x_min / bw))
    band_end_idx   = int(np.ceil(x_max  / bw))

    first_stiff = True
    first_soft  = True
    for b in range(band_start_idx, band_end_idx + 1):
        x0 = b * bw
        x1 = x0 + bw
        is_high = (b % 2 == 0)
        color   = 'steelblue' if is_high else 'sandybrown'
        label   = None
        if is_high and first_stiff:
            label = f'stiff (Kφ={kphi_h:.0f})'
            first_stiff = False
        elif not is_high and first_soft:
            label = f'soft  (Kφ={kphi_l:.0f})'
            first_soft = False
        ax.axvspan(x0, x1, color=color, alpha=alpha, linewidth=0,
                   label=label, zorder=0)


def plot_trajectory(df, title="Exp3 Curve — S-Path Trajectory"):
    from matplotlib.collections import LineCollection

    fig, ax = plt.subplots(figsize=(10, 7))
    fig.suptitle(f"{title}  |  {run_label(df)}", fontsize=12)

    px, py = df['pos_x'].values, df['pos_y'].values
    cte    = df['cross_track_error'].values

    # Y extent: S-curve spans y in [-0.75, +0.75]; add margin
    y_min = -ARC_RADIUS - 1.0
    y_max =  ARC_RADIUS + 1.0

    # Stiffness band shading (XY space)
    draw_xy_band_shading(ax, df, y_min, y_max)

    # Reference path — actual semicircles (dashed green)
    ref_x, ref_y = reference_path_xy()
    ax.plot(ref_x, ref_y, color='limegreen', linestyle='--', linewidth=2.0,
            alpha=0.9, label='reference path', zorder=2)

    # Key point markers: start, midpoint, end
    for (wx, wy), marker, label in [
        (S_START, 's', 'start'),
        (S_MID,   'o', 'mid'),
        (S_END,   '*', 'end'),
    ]:
        ax.plot(wx, wy, marker=marker, color='limegreen', markersize=10,
                markeredgecolor='darkgreen', markeredgewidth=0.8,
                label=label, zorder=4)

    # Rover path colored by |CTE|
    points   = np.array([px, py]).T.reshape(-1, 1, 2)
    segments = np.concatenate([points[:-1], points[1:]], axis=1)
    norm = plt.Normalize(0, np.percentile(np.abs(cte), 95) + 1e-6)
    lc   = LineCollection(segments, cmap='hot_r', norm=norm,
                          linewidth=2.5, zorder=3)
    lc.set_array(np.abs(cte[:-1]))
    ax.add_collection(lc)
    plt.colorbar(lc, ax=ax, label='|cross-track error| (m)', shrink=0.8)

    # Direction arrow at start
    if len(px) > 3:
        ax.annotate('', xy=(px[2], py[2]), xytext=(px[0], py[0]),
                    arrowprops=dict(arrowstyle='->', color='black', lw=1.5),
                    zorder=5)

    # X range covers the full S-curve (0 to 3 m) with margin
    ax.set_xlim(-0.5, 3.5)
    ax.set_ylim(y_min, y_max)
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.set_aspect('equal')
    ax.grid(True, alpha=0.25, zorder=1)
    ax.legend(fontsize=8, loc='upper right')

    save_fig(fig, "exp3_curve_traj", df)
    plt.show()


def plot_single(df, title="Exp3 Curve — Alternating Stiffness S-Curve"):
    fig = plt.figure(figsize=(18, 10))
    fig.suptitle(f"{title}  |  {run_label(df)}", fontsize=13)

    gs = gridspec.GridSpec(3, 3, figure=fig, hspace=0.55, wspace=0.38,
                           top=0.93, bottom=0.07)

    ax_cte    = fig.add_subplot(gs[0, :2])
    ax_herr   = fig.add_subplot(gs[0,  2])
    ax_sink   = fig.add_subplot(gs[1, :2])
    ax_sdiff  = fig.add_subplot(gs[1,  2])
    ax_torque = fig.add_subplot(gs[2,  0])
    ax_vel    = fig.add_subplot(gs[2,  1])
    ax_cum    = fig.add_subplot(gs[2,  2])

    t = df['time_s']

    # --- Cross-track error (+ band transitions + turn phases) ---
    ang_vel_err = df['yaw_rate'] - df['cmd_omega']
    ax_cte.set_title("Angular Velocity: Commanded vs Actual")
    ax_cte.set_xlabel("time (s)")
    ax_cte.set_ylabel("rad/s")
    draw_band_shading(ax_cte, df)
    draw_band_transitions(ax_cte, df)
    ax_cte.plot(t, df['cmd_omega'],    color='steelblue',  linewidth=1.5,
                label='cmd ω', zorder=3)
    ax_cte.plot(t, df['yaw_rate'], color='crimson',    linewidth=1.5,
                label='actual ω', zorder=3)
    ax_cte.fill_between(t, df['cmd_omega'], df['yaw_rate'],
                        alpha=0.2, color='purple', label='ω error', zorder=2)
    ax_cte.axhline(0, color='k', linestyle='--', alpha=0.4)
    ax_cte.legend(fontsize=7, loc='upper right')
    ax_cte.grid(True, alpha=0.3)

    # --- Heading error ---
    ax_herr.set_title("Heading Error")
    ax_herr.set_xlabel("time (s)")
    ax_herr.set_ylabel("rad")
    draw_band_shading(ax_herr, df)
    ax_herr.plot(t, df['heading_error'], color='darkorange', linewidth=1.5)
    ax_herr.axhline(0, color='k', linestyle='--', alpha=0.4)
    ax_herr.grid(True, alpha=0.3)

    # --- Per-wheel sinkage ---
    ax_sink.set_title("Per-Wheel Sinkage")
    ax_sink.set_xlabel("time (s)")
    ax_sink.set_ylabel("m")
    draw_band_shading(ax_sink, df)
    for i, (lbl, col) in enumerate(zip(WHEEL_LABELS, WHEEL_COLORS)):
        ax_sink.plot(t, df[f'w{i}_sinkage'], color=col, linewidth=1, label=lbl)
    ax_sink.plot(t, df['left_avg_sinkage'],  'b--', linewidth=1.5, alpha=0.8,
                 label='left avg')
    ax_sink.plot(t, df['right_avg_sinkage'], 'r--', linewidth=1.5, alpha=0.8,
                 label='right avg')
    ax_sink.legend(fontsize=7)
    ax_sink.grid(True, alpha=0.3)

    # --- Sinkage diff ---
    ax_sdiff.set_title("Sinkage Diff (right − left)")
    ax_sdiff.set_xlabel("time (s)")
    ax_sdiff.set_ylabel("m")
    draw_band_shading(ax_sdiff, df)
    ax_sdiff.plot(t, df['sinkage_diff_lr'], color='purple', linewidth=1.5)
    ax_sdiff.fill_between(t, df['sinkage_diff_lr'], 0, alpha=0.15, color='purple')
    ax_sdiff.axhline(0, color='k', linestyle='--', alpha=0.4)
    ax_sdiff.grid(True, alpha=0.3)

    # --- Torque diff ---
    ax_torque.set_title("Torque Diff (right − left avg)")
    ax_torque.set_xlabel("time (s)")
    ax_torque.set_ylabel("Nm")
    draw_band_shading(ax_torque, df)
    ax_torque.plot(t, df['torque_diff_lr'], color='darkgreen', linewidth=1.5)
    ax_torque.fill_between(t, df['torque_diff_lr'], 0, alpha=0.15, color='darkgreen')
    ax_torque.axhline(0, color='k', linestyle='--', alpha=0.4)
    ax_torque.grid(True, alpha=0.3)

    # --- Velocity residual ---
    ax_vel.set_title("Velocity Residual (actual − cmd)")
    ax_vel.set_xlabel("time (s)")
    ax_vel.set_ylabel("m/s")
    draw_band_shading(ax_vel, df)
    ax_vel.plot(t, df['vel_residual'], color='teal', linewidth=1.5,
                label='residual')
    ax_vel.plot(t, df['cmd_v'], 'b--', linewidth=1, alpha=0.6,
                label='cmd v')
    ax_vel.plot(t, df['speed'], 'b-', linewidth=1, alpha=0.8,
                label='actual v')
    ax_vel.legend(fontsize=7)
    ax_vel.grid(True, alpha=0.3)

    # --- Cumulative sinkage diff ---
    ax_cum.set_title("Cumulative Sinkage Diff\n(∫ right−left dt)")
    ax_cum.set_xlabel("time (s)")
    ax_cum.set_ylabel("m·s")
    draw_band_shading(ax_cum, df)
    ax_cum.plot(t, df['cum_sinkage_diff'], color='indigo', linewidth=1.5)
    ax_cum.fill_between(t, df['cum_sinkage_diff'], 0, alpha=0.15, color='indigo')
    ax_cum.axhline(0, color='k', linestyle='--', alpha=0.4)
    ax_cum.grid(True, alpha=0.3)

    save_fig(fig, "exp3_curve_dash", df)
    plot_trajectory(df)
    plt.show()


# =============================================================================
# Multi-run comparison (enhanced with turn vs straight peak CTE bar chart)
# =============================================================================

def plot_comparison(runs):
    n    = len(runs)
    cmap = cm.get_cmap('plasma', n)

    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    fig.suptitle("Exp3 Curve — Alternating Stiffness Comparison", fontsize=13)

    ax_cte   = axes[0, 0]
    ax_sdiff = axes[0, 1]
    ax_cum   = axes[0, 2]
    ax_tdiff = axes[1, 0]
    ax_vres  = axes[1, 1]
    ax_peak  = axes[1, 2]

    peak_cte_list    = []
    contrast_list    = []
    label_list       = []
    turn_peak_list   = []
    straight_peak_list = []

    for idx, (label, df) in enumerate(runs):
        color = cmap(idx)
        t     = df['time_s']

        ax_cte.plot(t, df['cross_track_error'].abs(),
                    color=color, linewidth=1.5, label=label)
        ax_sdiff.plot(t, df['sinkage_diff_lr'],
                      color=color, linewidth=1.5, label=label)
        ax_cum.plot(t, df['cum_sinkage_diff'],
                    color=color, linewidth=1.5, label=label)
        ax_tdiff.plot(t, df['torque_diff_lr'],
                      color=color, linewidth=1.5, label=label)
        ax_vres.plot(t, df['vel_residual'],
                     color=color, linewidth=1.5, label=label)

        # Peak |CTE| (mean of top 10%)
        vals = np.sort(np.abs(df['cross_track_error'].values))
        peak = float(np.mean(vals[int(0.9 * len(vals)):]))
        hi   = df['kphi_high'].iloc[0]
        lo   = df['kphi_low'].iloc[0]
        contrast = hi / max(lo, 1.0)
        peak_cte_list.append(peak)
        contrast_list.append(contrast)
        label_list.append(label)

        # Turn vs straight peak |CTE|
        turning_mask = np.abs(df['cmd_omega'].values) > TURN_OMEGA_THRESH
        abs_cte = np.abs(df['cross_track_error'].values)
        turn_cte     = abs_cte[turning_mask]
        straight_cte = abs_cte[~turning_mask]
        turn_peak_list.append(float(np.mean(np.sort(turn_cte)[int(0.9 * len(turn_cte)):])) if len(turn_cte) > 0 else 0.0)
        straight_peak_list.append(float(np.mean(np.sort(straight_cte)[int(0.9 * len(straight_cte)):])) if len(straight_cte) > 0 else 0.0)

    for ax, title, ylabel in [
        (ax_cte,   "|Cross-Track Error|",           "m"),
        (ax_sdiff, "Sinkage Diff (right − left)",    "m"),
        (ax_cum,   "Cumulative Sinkage Diff",         "m·s"),
        (ax_tdiff, "Torque Diff (right − left avg)",  "Nm"),
        (ax_vres,  "Velocity Residual",               "m/s"),
    ]:
        ax.set_title(title)
        ax.set_xlabel("time (s)")
        ax.set_ylabel(ylabel)
        ax.axhline(0, color='k', linestyle='--', alpha=0.4)
        ax.legend(fontsize=7)
        ax.grid(True, alpha=0.3)

    # Peak CTE vs contrast ratio (scatter)
    ax_peak.scatter(contrast_list, peak_cte_list,
                    c=range(n), cmap='plasma', s=80, zorder=3)
    ax_peak.plot(contrast_list, peak_cte_list, 'k--', linewidth=1, alpha=0.5)
    for c, p, lb in zip(contrast_list, peak_cte_list, label_list):
        ax_peak.annotate(lb, (c, p),
                         textcoords="offset points", xytext=(4, 4), fontsize=7)
    ax_peak.set_title("Peak |CTE| vs Kphi Contrast Ratio")
    ax_peak.set_xlabel("kphi_high / kphi_low")
    ax_peak.set_ylabel("peak |CTE| (m)")
    ax_peak.grid(True, alpha=0.3)

    plt.tight_layout()
    save_fig(fig, "exp3_curve_comparison")
    plt.show()

    # --- Separate figure: turn vs straight peak CTE per run ---
    plot_turn_vs_straight(runs, turn_peak_list, straight_peak_list, label_list)


def plot_turn_vs_straight(runs, turn_peaks, straight_peaks, labels):
    """Bar chart: peak |CTE| during turning vs straight phases per run."""
    fig, ax = plt.subplots(figsize=(10, 5))
    fig.suptitle("Peak |CTE|: Turning vs Straight Phases", fontsize=13)

    x      = np.arange(len(labels))
    width  = 0.35
    bars_t = ax.bar(x - width / 2, turn_peaks,     width, label='turning',  color='gold',      alpha=0.85)
    bars_s = ax.bar(x + width / 2, straight_peaks, width, label='straight', color='steelblue', alpha=0.85)

    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=15, ha='right', fontsize=8)
    ax.set_ylabel("peak |CTE| (m)")
    ax.set_xlabel("run")
    ax.legend()
    ax.grid(True, axis='y', alpha=0.3)

    # Annotate ratio
    for xi, (tp, sp) in enumerate(zip(turn_peaks, straight_peaks)):
        if sp > 1e-6:
            ratio = tp / sp
            ax.text(xi, max(tp, sp) + 0.01, f'{ratio:.1f}×', ha='center',
                    fontsize=8, color='darkred')

    plt.tight_layout()
    save_fig(fig, "exp3_curve_turn_vs_straight")
    plt.show()


# =============================================================================
# NEW: RMA motivation plots
# =============================================================================

def compute_lagged_correlation(df, max_lag_steps=100):
    """
    Compute Pearson correlation between cum_sinkage_diff(t - lag) and |CTE(t)|
    for lags from 0 to max_lag_steps (in log steps, i.e. * LOG_INTERVAL seconds).
    Returns (lags_s, correlations).
    """
    csd  = df['cum_sinkage_diff'].values
    cte  = np.abs(df['cross_track_error'].values)
    dt   = log_dt(df)  # log interval

    lags_s = []
    corrs  = []
    for lag in range(0, min(max_lag_steps + 1, len(csd))):
        if lag == 0:
            x, y = csd, cte
        else:
            x, y = csd[:-lag], cte[lag:]
        if len(x) < 10:
            break
        c = np.corrcoef(x, y)[0, 1]
        lags_s.append(lag * dt)
        corrs.append(c)

    return np.array(lags_s), np.array(corrs)


def compute_rma_window_features(df, window=None):
    """
    For each timestep t, compute mean and std of vel_residual over
    the preceding `window` steps. Returns arrays aligned with df[window:].
    """
    if window is None:
        window = steps(df, RMA_WINDOW_S)
    vr   = df['vel_residual'].values
    cte  = np.abs(df['cross_track_error'].values)
    t    = df['time_s'].values

    means, stds, ctes, times = [], [], [], []
    for i in range(window, len(vr)):
        window_vals = vr[i - window:i]
        means.append(np.mean(window_vals))
        stds.append(np.std(window_vals))
        ctes.append(cte[i])
        times.append(t[i])

    return (np.array(means), np.array(stds),
            np.array(ctes), np.array(times))


def plot_motivation(df, title="Exp3 Curve — RMA Motivation"):
    """
    Four-panel figure making the case for history-based correction:
      1. Lagged correlation: cum_sinkage_diff(t-τ) vs |CTE(t)|
      2. Velocity residual window mean vs |CTE| (scatter, colored by time)
      3. CTE with band transitions + turn phases annotated
      4. Instantaneous sinkage_diff vs |CTE| scatter (for contrast with #2)
    """
    fig = plt.figure(figsize=(18, 10))
    fig.suptitle(f"{title}  |  {run_label(df)}", fontsize=13)

    gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.45, wspace=0.35,
                           top=0.92, bottom=0.08)

    ax_lag    = fig.add_subplot(gs[0, 0])
    ax_rma    = fig.add_subplot(gs[0, 1])
    ax_cte    = fig.add_subplot(gs[1, 0])
    ax_inst   = fig.add_subplot(gs[1, 1])

    t = df['time_s']

    # ------------------------------------------------------------------
    # Panel 1 — Lagged correlation
    # ------------------------------------------------------------------
    lags_s, corrs = compute_lagged_correlation(df, max_lag_steps=steps(df, MAX_LAG_S))

    ax_lag.plot(lags_s, corrs, color='indigo', linewidth=2)
    ax_lag.axhline(0, color='k', linestyle='--', alpha=0.4)

    # Mark the lag of peak correlation
    if len(corrs) > 0:
        peak_idx = np.argmax(np.abs(corrs))
        ax_lag.axvline(lags_s[peak_idx], color='crimson', linestyle='--',
                       linewidth=1.5,
                       label=f'peak corr @ τ={lags_s[peak_idx]:.1f}s '
                             f'(r={corrs[peak_idx]:.2f})')
        # Mark the RMA window length
        rma_lag = RMA_WINDOW_S
        ax_lag.axvline(rma_lag, color='darkorange', linestyle=':',
                       linewidth=1.5, label=f'RMA window ({rma_lag:.1f}s)')

    ax_lag.set_title("Lagged Correlation\ncum_sinkage_diff(t−τ)  vs  |CTE(t)|")
    ax_lag.set_xlabel("lag τ (s)")
    ax_lag.set_ylabel("Pearson r")
    ax_lag.legend(fontsize=8)
    ax_lag.grid(True, alpha=0.3)
    ax_lag.annotate(
        "If r increases with τ,\npast state predicts error\nbetter than present",
        xy=(0.97, 0.05), xycoords='axes fraction',
        ha='right', va='bottom', fontsize=8,
        bbox=dict(boxstyle='round,pad=0.3', fc='lightyellow', alpha=0.8))

    # ------------------------------------------------------------------
    # Panel 2 — RMA window features vs |CTE| (scatter)
    # ------------------------------------------------------------------
    means, stds, ctes, times = compute_rma_window_features(df)

    sc = ax_rma.scatter(means, ctes, c=times, cmap='viridis',
                        s=15, alpha=0.6, zorder=2)
    plt.colorbar(sc, ax=ax_rma, label='time (s)')

    # Fit a linear trend
    if len(means) > 5:
        coeffs = np.polyfit(means, ctes, 1)
        x_fit  = np.linspace(means.min(), means.max(), 100)
        ax_rma.plot(x_fit, np.polyval(coeffs, x_fit),
                    'r--', linewidth=1.5,
                    label=f'linear fit (slope={coeffs[0]:.3f})')

    ax_rma.set_title(f"RMA Encoder Input vs |CTE|\n"
                     f"mean(vel_residual, {RMA_WINDOW_S:.0f} s window)  vs  |CTE(t)|")
    ax_rma.set_xlabel(f"mean vel_residual over {RMA_WINDOW_S:.0f} s (m/s)")
    ax_rma.set_ylabel("|CTE| (m)")
    ax_rma.legend(fontsize=8)
    ax_rma.grid(True, alpha=0.3)
    ax_rma.annotate(
        "Trend here means the\nRMA encoder input carries\nreal CTE information",
        xy=(0.97, 0.95), xycoords='axes fraction',
        ha='right', va='top', fontsize=8,
        bbox=dict(boxstyle='round,pad=0.3', fc='lightyellow', alpha=0.8))

    # ------------------------------------------------------------------
    # Panel 3 — CTE annotated with band transitions + turn phases
    # ------------------------------------------------------------------
    draw_band_shading(ax_cte, df)
    draw_band_transitions(ax_cte, df)

    ax_cte.plot(t, df['cross_track_error'], color='crimson', linewidth=1.5,
                zorder=3, label='CTE')
    ax_cte.fill_between(t, df['cross_track_error'], 0,
                        alpha=0.15, color='crimson', zorder=2)
    ax_cte.axhline(0, color='k', linestyle='--', alpha=0.4)

    ax_cte.set_title("CTE with Band Transitions & Turn Phases\n"
                     "(blue=stiff band, tan=soft band, gold=turning, "
                     "gray dashed=transition)")
    ax_cte.set_xlabel("time (s)")
    ax_cte.set_ylabel("CTE (m)")
    ax_cte.legend(fontsize=7, loc='upper right')
    ax_cte.grid(True, alpha=0.3)

    # ------------------------------------------------------------------
    # Panel 4 — Instantaneous sinkage_diff vs |CTE| (baseline comparison)
    # ------------------------------------------------------------------
    sink_diff = df['sinkage_diff_lr'].values
    abs_cte   = np.abs(df['cross_track_error'].values)
    times_all = t.values

    sc2 = ax_inst.scatter(sink_diff, abs_cte, c=times_all, cmap='viridis',
                          s=15, alpha=0.6, zorder=2)
    plt.colorbar(sc2, ax=ax_inst, label='time (s)')

    if len(sink_diff) > 5:
        coeffs2 = np.polyfit(sink_diff, abs_cte, 1)
        x_fit2  = np.linspace(sink_diff.min(), sink_diff.max(), 100)
        ax_inst.plot(x_fit2, np.polyval(coeffs2, x_fit2),
                     'r--', linewidth=1.5,
                     label=f'linear fit (slope={coeffs2[0]:.3f})')

    r_inst = np.corrcoef(sink_diff, abs_cte)[0, 1]
    r_rma  = np.corrcoef(means, ctes)[0, 1] if len(means) > 1 else 0.0

    ax_inst.set_title(f"Instantaneous Sinkage Diff vs |CTE|\n"
                      f"(r={r_inst:.2f}  vs  RMA window r={r_rma:.2f})")
    ax_inst.set_xlabel("sinkage_diff_lr (m)")
    ax_inst.set_ylabel("|CTE| (m)")
    ax_inst.legend(fontsize=8)
    ax_inst.grid(True, alpha=0.3)
    ax_inst.annotate(
        "Compare r here vs Panel 2:\nif window r > instant r,\n"
        "history improves prediction",
        xy=(0.97, 0.95), xycoords='axes fraction',
        ha='right', va='top', fontsize=8,
        bbox=dict(boxstyle='round,pad=0.3', fc='lightyellow', alpha=0.8))

    save_fig(fig, "exp3_curve_motivation", df)
    plt.show()


def plot_motivation_comparison(runs):
    """
    Overlay lagged correlation curves for all runs on one plot,
    plus a summary table of r(instantaneous) vs r(RMA window).
    """
    n    = len(runs)
    cmap = cm.get_cmap('plasma', n)

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle("Exp3 Curve — History Dependence Across Runs", fontsize=13)

    ax_lag = axes[0]
    ax_bar = axes[1]

    r_inst_list = []
    r_rma_list  = []
    label_list  = []

    for idx, (label, df) in enumerate(runs):
        color  = cmap(idx)
        lags_s, corrs = compute_lagged_correlation(df, max_lag_steps=steps(df, MAX_LAG_S))
        ax_lag.plot(lags_s, corrs, color=color, linewidth=1.8, label=label)

        # Summary correlations
        sink_diff = df['sinkage_diff_lr'].values
        abs_cte   = np.abs(df['cross_track_error'].values)
        r_inst    = np.corrcoef(sink_diff, abs_cte)[0, 1]

        means, _, ctes, _ = compute_rma_window_features(df)
        r_rma = np.corrcoef(means, ctes)[0, 1] if len(means) > 1 else 0.0

        r_inst_list.append(r_inst)
        r_rma_list.append(r_rma)
        label_list.append(label)

    dt = runs[0][1]['time_s'].iloc[1] - runs[0][1]['time_s'].iloc[0]
    rma_lag = RMA_WINDOW_S
    ax_lag.axvline(rma_lag, color='k', linestyle=':', linewidth=1.5,
                   label=f'RMA window ({rma_lag:.1f}s)')
    ax_lag.axhline(0, color='k', linestyle='--', alpha=0.4)
    ax_lag.set_title("Lagged Correlation: cum_sinkage_diff(t−τ) vs |CTE(t)|")
    ax_lag.set_xlabel("lag τ (s)")
    ax_lag.set_ylabel("Pearson r")
    ax_lag.legend(fontsize=7)
    ax_lag.grid(True, alpha=0.3)

    # Bar chart: instantaneous vs RMA window correlation per run
    x     = np.arange(len(label_list))
    width = 0.35
    ax_bar.bar(x - width / 2, r_inst_list, width,
               label='instantaneous sinkage_diff', color='steelblue', alpha=0.85)
    ax_bar.bar(x + width / 2, r_rma_list,  width,
               label=f'RMA window ({RMA_WINDOW_S:.0f} s)', color='darkorange', alpha=0.85)
    ax_bar.set_xticks(x)
    ax_bar.set_xticklabels(label_list, rotation=15, ha='right', fontsize=8)
    ax_bar.set_ylabel("Pearson r with |CTE|")
    ax_bar.set_title("Instantaneous vs History-Window\nCorrelation with |CTE|")
    ax_bar.legend(fontsize=8)
    ax_bar.grid(True, axis='y', alpha=0.3)
    ax_bar.annotate(
        "Orange > blue means\nhistory window predicts\nerror better than\ninstantaneous state",
        xy=(0.97, 0.97), xycoords='axes fraction',
        ha='right', va='top', fontsize=8,
        bbox=dict(boxstyle='round,pad=0.3', fc='lightyellow', alpha=0.8))

    plt.tight_layout()
    save_fig(fig, "exp3_curve_motivation_comparison")
    plt.show()


# =============================================================================
# Live mode — polls CSV every second, redraws dashboard in real time
# =============================================================================

def plot_live(log_path):
    """
    Watch log_path and redraw the single-run dashboard every second.
    Uses matplotlib.animation.FuncAnimation so the Tk event loop stays alive.
    Detects sim completion when the file stops growing for 5 consecutive polls.
    """
    print(f"Live mode watching: {log_path}")
    print("Waiting for data... (Ctrl-C to stop)")

    fig = plt.figure(figsize=(18, 10))
    fig.suptitle(f"LIVE — {os.path.basename(log_path)}", fontsize=13)

    gs = gridspec.GridSpec(3, 3, figure=fig, hspace=0.55, wspace=0.38,
                           top=0.93, bottom=0.07)

    ax_cte    = fig.add_subplot(gs[0, :2])
    ax_herr   = fig.add_subplot(gs[0,  2])
    ax_sink   = fig.add_subplot(gs[1, :2])
    ax_sdiff  = fig.add_subplot(gs[1,  2])
    ax_torque = fig.add_subplot(gs[2,  0])
    ax_vel    = fig.add_subplot(gs[2,  1])
    ax_cum    = fig.add_subplot(gs[2,  2])

    all_axes = [ax_cte, ax_herr, ax_sink, ax_sdiff, ax_torque, ax_vel, ax_cum]

    state = {'last_size': -1, 'stale_count': 0, 'done': False}

    def update(_frame):
        if state['done']:
            return

        try:
            current_size = os.path.getsize(log_path)
        except OSError:
            return  # file not yet created

        if current_size == state['last_size']:
            state['stale_count'] += 1
            if state['stale_count'] >= 5:
                state['done'] = True
                fig.suptitle(
                    f"DONE — {os.path.basename(log_path)}",
                    fontsize=13, color='green')
                print("\nSimulation complete (file stopped growing). "
                      "Close the window to exit.")
            return

        state['last_size']   = current_size
        state['stale_count'] = 0

        try:
            df = pd.read_csv(log_path)
        except Exception:
            return
        if len(df) < 2:
            return

        t = df['time_s']

        for ax in all_axes:
            ax.cla()
            ax.grid(True, alpha=0.3)

        # Cross-track error
        draw_band_shading(ax_cte, df)
        draw_band_transitions(ax_cte, df)
        ax_cte.plot(t, df['cmd_omega'],    color='steelblue', linewidth=1.5,
                    label='cmd ω', zorder=3)
        ax_cte.plot(t, df['yaw_rate'], color='crimson',   linewidth=1.5,
                    label='actual ω', zorder=3)
        ax_cte.fill_between(t, df['cmd_omega'], df['yaw_rate'],
                            alpha=0.2, color='purple', label='ω error', zorder=2)
        ax_cte.axhline(0, color='k', linestyle='--', alpha=0.4)
        ax_cte.set_title("Angular Velocity: Commanded vs Actual")
        ax_cte.set_xlabel("time (s)")
        ax_cte.set_ylabel("rad/s")
        ax_cte.legend(fontsize=7, loc='upper right')

        # Heading error
        draw_band_shading(ax_herr, df)
        ax_herr.plot(t, df['heading_error'], color='darkorange', linewidth=1.5)
        ax_herr.axhline(0, color='k', linestyle='--', alpha=0.4)
        ax_herr.set_title("Heading Error")
        ax_herr.set_xlabel("time (s)")
        ax_herr.set_ylabel("rad")

        # Per-wheel sinkage
        draw_band_shading(ax_sink, df)
        for i, (lbl, col) in enumerate(zip(WHEEL_LABELS, WHEEL_COLORS)):
            ax_sink.plot(t, df[f'w{i}_sinkage'], color=col, linewidth=1, label=lbl)
        ax_sink.plot(t, df['left_avg_sinkage'],  'b--', linewidth=1.5, alpha=0.8, label='left avg')
        ax_sink.plot(t, df['right_avg_sinkage'], 'r--', linewidth=1.5, alpha=0.8, label='right avg')
        ax_sink.set_title("Per-Wheel Sinkage")
        ax_sink.set_xlabel("time (s)")
        ax_sink.set_ylabel("m")
        ax_sink.legend(fontsize=7)

        # Sinkage diff
        draw_band_shading(ax_sdiff, df)
        ax_sdiff.plot(t, df['sinkage_diff_lr'], color='purple', linewidth=1.5)
        ax_sdiff.fill_between(t, df['sinkage_diff_lr'], 0, alpha=0.15, color='purple')
        ax_sdiff.axhline(0, color='k', linestyle='--', alpha=0.4)
        ax_sdiff.set_title("Sinkage Diff (right − left)")
        ax_sdiff.set_xlabel("time (s)")
        ax_sdiff.set_ylabel("m")

        # Torque diff
        draw_band_shading(ax_torque, df)
        ax_torque.plot(t, df['torque_diff_lr'], color='darkgreen', linewidth=1.5)
        ax_torque.fill_between(t, df['torque_diff_lr'], 0, alpha=0.15, color='darkgreen')
        ax_torque.axhline(0, color='k', linestyle='--', alpha=0.4)
        ax_torque.set_title("Torque Diff (right − left avg)")
        ax_torque.set_xlabel("time (s)")
        ax_torque.set_ylabel("Nm")

        # Velocity residual
        draw_band_shading(ax_vel, df)
        ax_vel.plot(t, df['vel_residual'],   color='teal', linewidth=1.5, label='residual')
        ax_vel.plot(t, df['cmd_v'],    'b--', linewidth=1, alpha=0.6, label='cmd v')
        ax_vel.plot(t, df['speed'], 'b-',  linewidth=1, alpha=0.8, label='actual v')
        ax_vel.set_title("Velocity Residual (actual − cmd)")
        ax_vel.set_xlabel("time (s)")
        ax_vel.set_ylabel("m/s")
        ax_vel.legend(fontsize=7)

        # Cumulative sinkage diff
        draw_band_shading(ax_cum, df)
        ax_cum.plot(t, df['cum_sinkage_diff'], color='indigo', linewidth=1.5)
        ax_cum.fill_between(t, df['cum_sinkage_diff'], 0, alpha=0.15, color='indigo')
        ax_cum.axhline(0, color='k', linestyle='--', alpha=0.4)
        ax_cum.set_title("Cumulative Sinkage Diff\n(∫ right−left dt)")
        ax_cum.set_xlabel("time (s)")
        ax_cum.set_ylabel("m·s")

        fig.suptitle(
            f"LIVE — {os.path.basename(log_path)}"
            f"  |  t={t.iloc[-1]:.1f}s  |  {len(df)} rows",
            fontsize=13, color='darkred')

        fig.canvas.draw_idle()

    ani = animation.FuncAnimation(   # noqa: F841 (keep reference alive)
        fig, update, interval=1000, cache_frame_data=False)

    plt.show()

    # Save final snapshot after window closes
    try:
        df_final = load_csv(log_path)
        if df_final is not None and len(df_final) > 1:
            save_fig(fig, "exp3_curve_live_final", df_final)
    except Exception:
        pass


# =============================================================================
# Entry point
# =============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Plot Experiment 3 Curve — S-curve on alternating stiffness terrain")
    parser.add_argument('--log',      default=None,
                        help="Path to a single exp3curve_kphi*.csv")
    parser.add_argument('--compare',  action='store_true',
                        help="Compare all exp3curve_kphi*.csv in the logs dir")
    parser.add_argument('--motivate', action='store_true',
                        help="Generate RMA motivation plots (single or all runs)")
    parser.add_argument('--live',     action='store_true',
                        help="Live dashboard: poll CSV every second while sim runs")
    args = parser.parse_args()

    os.makedirs(PLOTS_DIR, exist_ok=True)

    def resolve_log():
        if args.log:
            return args.log
        candidates = sorted(glob.glob(os.path.join(LOGS_DIR, "exp3curve_kphi*.csv")))
        if candidates:
            path = candidates[-1]
            print(f"No --log specified; using most recent: {path}")
            return path
        print(f"No exp3 log files found in {LOGS_DIR}")
        return None

    def load_all_runs():
        pattern = os.path.join(LOGS_DIR, "exp3curve_kphi*.csv")
        paths   = sorted(glob.glob(pattern))
        if not paths:
            print(f"No files matching: {pattern}")
            return []
        runs = []
        for p in paths:
            df = load_csv(p)
            if df is not None:
                runs.append((run_label(df), df))
                print(f"  {runs[-1][0]}  rows={len(df)}  {p}")
        runs.sort(key=lambda x: x[1]['kphi_high'].iloc[0] /
                                  max(x[1]['kphi_low'].iloc[0], 1.0),
                  reverse=True)
        return runs

    if args.live:
        log_path = resolve_log()
        if log_path is None:
            # If the file doesn't exist yet, wait for it to appear
            if args.log:
                log_path = args.log
                print(f"File not yet created, will watch: {log_path}")
            else:
                print("No log path specified and no existing logs found. "
                      "Use --log path/to/exp3curve_kphi*.csv")
                return
        plot_live(log_path)

    elif args.motivate:
        if args.compare:
            print("Loading all runs for motivation comparison...")
            runs = load_all_runs()
            if runs:
                plot_motivation_comparison(runs)
                plot_motivation(runs[0][1])
        else:
            log_path = resolve_log()
            if log_path and os.path.exists(log_path):
                df = load_csv(log_path)
                if df is not None:
                    plot_motivation(df)

    elif args.compare:
        print("Loading all runs for comparison...")
        runs = load_all_runs()
        if runs:
            plot_comparison(runs)

    else:
        log_path = resolve_log()
        if log_path is None or not os.path.exists(log_path):
            print(f"Log not found: {log_path}")
            return
        df = load_csv(log_path)
        if df is not None:
            plot_single(df)


if __name__ == '__main__':
    main()