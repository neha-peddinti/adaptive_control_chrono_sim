#!/usr/bin/env python3
"""
Experiment 4 — Concentric stiffness rings, inward spiral path.

Ring layout (outer to inner):
  r in [2.0, 2.5] m  →  Kphi = 40000
  r in [1.5, 2.0] m  →  Kphi = 30000
  r in [1.0, 1.5] m  →  Kphi = 20000
  r in [0.5, 1.0] m  →  Kphi =  5000
  r in [0.0, 0.5] m  →  Kphi =  2000

Modes:
  Single run:  python3 exp4_plot.py [--log path/to/exp4_concentric.csv]
  Live:        python3 exp4_plot.py --live [--log path/to/exp4_concentric.csv]

Requires X11 forwarding: ssh -Y username@vm-ip
"""

import matplotlib
matplotlib.use('TkAgg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.animation as animation
import matplotlib.patches as mpatches
import matplotlib.collections as mc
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

# Ring geometry (outer to inner)
RING_RADII = [2.5, 2.0, 1.5, 1.0, 0.5, 0.0]  # boundaries
RING_KPHI  = [40000, 20000, 10000, 5000, 2000]  # must match RING_KPHI in exp4_concentric_stiffness.cpp
RING_COLORS = ['#2166ac', '#4393c3', '#92c5de', '#f4a582', '#d6604d']  # blue->red

START_POS = (2.5, 0.0)
GOAL_POS  = (0.0, 0.0)



def smooth(series, window=15):
    """Centered rolling average. Edges use available data (no NaNs)."""
    return pd.Series(series).rolling(window=window, center=True, min_periods=1).mean()


def load_csv(path):
    try:
        return pd.read_csv(path)
    except Exception as e:
        print(f"Warning: could not load {path}: {e}")
        return None


def save_fig(fig, prefix, suffix=''):
    os.makedirs(PLOTS_DIR, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    fname = f"{prefix}{suffix}_{ts}.png"
    path = os.path.join(PLOTS_DIR, fname)
    fig.savefig(path, dpi=150, bbox_inches='tight')
    print(f"Saved: {path}")
    return path


# =============================================================================
# Drawing helpers
# =============================================================================

def draw_ring_shading_xy(ax):
    """Draw filled concentric rings on an XY axes."""
    for i, (r_out, r_in, color, kphi) in enumerate(zip(
            RING_RADII[:-1], RING_RADII[1:], RING_COLORS, RING_KPHI)):
        outer = plt.Circle((0, 0), r_out, color=color, alpha=0.25, zorder=0)
        inner = plt.Circle((0, 0), r_in,  color='white', alpha=1.0,  zorder=0)
        ax.add_patch(outer)
        # Use a wedge approach: just draw the annulus as a filled circle,
        # then overdraw the inner part white. Simpler: use two circles.
        # Actually redraw inner with background color is fragile; use patches properly.
        # Better: draw annulus using a donut patch via two circles stacked.
    # Redraw properly using PathPatch annuli
    ax.cla()  # will be called before other drawing, so ok to clear
    for i, (r_out, r_in, color, kphi) in enumerate(zip(
            RING_RADII[:-1], RING_RADII[1:], RING_COLORS, RING_KPHI)):
        ring = mpatches.Annulus((0, 0), r_out, r_out - r_in,
                                color=color, alpha=0.3, zorder=0,
                                label=f'Kφ={kphi:.0f}')
        ax.add_patch(ring)


def draw_rings_xy(ax):
    """Draw filled concentric ring annuli on an XY axes. Does not clear ax."""
    for i, (r_out, r_in, color, kphi) in enumerate(zip(
            RING_RADII[:-1], RING_RADII[1:], RING_COLORS, RING_KPHI)):
        ring = mpatches.Annulus((0, 0), r_out, r_out - r_in,
                                color=color, alpha=0.3, zorder=0,
                                label=f'Kφ={kphi:.0f}')
        ax.add_patch(ring)
    # Ring boundary circles
    for r in RING_RADII[1:-1]:
        circle = plt.Circle((0, 0), r, fill=False, edgecolor='gray',
                             linewidth=0.8, linestyle='--', alpha=0.5, zorder=1)
        ax.add_patch(circle)


def draw_ring_shading_time(ax, df, alpha=0.15):
    """
    Shade time-axis plots by the ring (kphi_at_rover) the rover is in.
    Consecutive rows in the same ring are merged into one span.
    """
    if 'ring_idx' not in df.columns:
        return
    t    = df['time_s'].values
    ring = df['ring_idx'].values

    i = 0
    first = [True] * len(RING_KPHI)
    while i < len(t) - 1:
        r = ring[i]
        j = i + 1
        while j < len(t) and ring[j] == r:
            j += 1
        idx = int(np.clip(r, 0, len(RING_COLORS) - 1))
        label = f'Kφ={RING_KPHI[idx]:.0f}' if first[idx] else None
        first[idx] = False
        ax.axvspan(t[i], t[min(j, len(t) - 1)],
                   color=RING_COLORS[idx], alpha=alpha, linewidth=0,
                   label=label)
        i = j


def draw_ring_transitions(ax, df, alpha=0.6):
    """Vertical dashed lines at ring boundary crossings."""
    if 'ring_idx' not in df.columns:
        return
    t    = df['time_s'].values
    ring = df['ring_idx'].values
    first = True
    for i in range(1, len(ring)):
        if ring[i] != ring[i - 1]:
            ax.axvline(t[i], color='gray', linestyle=':', linewidth=1.2,
                       alpha=alpha, label='ring transition' if first else None)
            first = False


# =============================================================================
# Trajectory plot
# =============================================================================

def plot_trajectory(df, ax=None, title="Exp4: Concentric Stiffness Trajectory"):
    from matplotlib.collections import LineCollection

    standalone = ax is None
    if standalone:
        fig, ax = plt.subplots(figsize=(8, 8))
        fig.suptitle(f"{title}", fontsize=12)

    px, py = df['pos_x'].values, df['pos_y'].values
    ang_err = np.abs(df['yaw_rate'].values - df['cmd_omega'].values)

    # Ring shading
    draw_rings_xy(ax)

    # Reference: straight line from start to goal
    ax.plot([START_POS[0], GOAL_POS[0]], [START_POS[1], GOAL_POS[1]],
            'g--', linewidth=1.5, alpha=0.6, label='direct line', zorder=2)

    # Rover path colored by |angular velocity error|
    points   = np.array([px, py]).T.reshape(-1, 1, 2)
    segments = np.concatenate([points[:-1], points[1:]], axis=1)
    norm = plt.Normalize(0, np.percentile(ang_err, 95) + 1e-6)
    lc   = LineCollection(segments, cmap='hot_r', norm=norm,
                          linewidth=2.5, zorder=3)
    lc.set_array(ang_err[:-1])
    ax.add_collection(lc)
    if standalone:
        plt.colorbar(lc, ax=ax, label='|ω error| (rad/s)', shrink=0.8)

    # Start / goal markers
    ax.plot(*START_POS, 's', color='limegreen', markersize=12,
            markeredgecolor='darkgreen', label='start', zorder=5)
    ax.plot(*GOAL_POS,  '*', color='limegreen', markersize=14,
            markeredgecolor='darkgreen', label='goal',  zorder=5)

    # Direction arrow
    if len(px) > 3:
        ax.annotate('', xy=(px[2], py[2]), xytext=(px[0], py[0]),
                    arrowprops=dict(arrowstyle='->', color='black', lw=1.5),
                    zorder=6)

    margin = 0.3
    ax.set_xlim(-RING_RADII[0] - margin, RING_RADII[0] + margin)
    ax.set_ylim(-RING_RADII[0] - margin, RING_RADII[0] + margin)
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.set_aspect('equal')
    ax.grid(True, alpha=0.2, zorder=1)
    ax.legend(fontsize=7, loc='upper right')

    if standalone:
        save_fig(fig, "exp4_traj")
        plt.show()


# =============================================================================
# Single-run dashboard
# =============================================================================

def plot_single(df):
    fig = plt.figure(figsize=(12, 10))
    fig.suptitle("Exp4: Concentric Stiffness Rings", fontsize=13)

    gs = gridspec.GridSpec(3, 2, figure=fig, hspace=0.55, wspace=0.38,
                           top=0.93, bottom=0.07)

    ax_angvel = fig.add_subplot(gs[0, :])
    ax_sink   = fig.add_subplot(gs[1, 0])
    ax_sdiff  = fig.add_subplot(gs[1, 1])
    ax_torque = fig.add_subplot(gs[2, 0])
    ax_vel    = fig.add_subplot(gs[2, 1])

    t = df['time_s']

    # --- Angular velocity: commanded vs actual ---
    draw_ring_shading_time(ax_angvel, df)
    draw_ring_transitions(ax_angvel, df)
    ax_angvel.plot(t, df['cmd_omega'],          color='steelblue', linewidth=1.5,
                   label='cmd ω', zorder=3)
    ax_angvel.plot(t, smooth(df['yaw_rate']), color='crimson',   linewidth=1.5,
                   label='actual ω', zorder=3)
    ax_angvel.fill_between(t, df['cmd_omega'], smooth(df['yaw_rate']),
                           alpha=0.2, color='purple', label='ω error', zorder=2)
    ax_angvel.axhline(0, color='k', linestyle='--', alpha=0.4)
    ax_angvel.set_title("Angular Velocity: Commanded vs Actual")
    ax_angvel.set_xlabel("time (s)")
    ax_angvel.set_ylabel("rad/s")
    ax_angvel.legend(fontsize=7, loc='lower right')
    ax_angvel.grid(True, alpha=0.3)

    # --- Per-wheel sinkage ---
    draw_ring_shading_time(ax_sink, df)
    for i, (lbl, col) in enumerate(zip(WHEEL_LABELS, WHEEL_COLORS)):
        ax_sink.plot(t, smooth(df[f'w{i}_sinkage']), color=col, linewidth=1, label=lbl)
    ax_sink.set_title("Per-Wheel Sinkage")
    ax_sink.set_xlabel("time (s)")
    ax_sink.set_ylabel("m")
    ax_sink.legend(fontsize=7, loc='upper left', bbox_to_anchor=(1.01, 1),
                   borderaxespad=0)
    ax_sink.grid(True, alpha=0.3)

    # --- Sinkage diff ---
    draw_ring_shading_time(ax_sdiff, df)
    ax_sdiff.plot(t, smooth(df['sinkage_diff_lr']), color='purple', linewidth=1.5)
    ax_sdiff.fill_between(t, smooth(df['sinkage_diff_lr']), 0, alpha=0.15, color='purple')
    ax_sdiff.axhline(0, color='k', linestyle='--', alpha=0.4)
    ax_sdiff.set_title("Sinkage Diff (right − left)")
    ax_sdiff.set_xlabel("time (s)")
    ax_sdiff.set_ylabel("m")
    ax_sdiff.grid(True, alpha=0.3)

    # --- Torque diff ---
    draw_ring_shading_time(ax_torque, df)
    ax_torque.plot(t, smooth(df['torque_diff_lr']), color='darkgreen', linewidth=1.5)
    ax_torque.fill_between(t, smooth(df['torque_diff_lr']), 0, alpha=0.15, color='darkgreen')
    ax_torque.axhline(0, color='k', linestyle='--', alpha=0.4)
    ax_torque.set_title("Torque Diff (right − left avg)")
    ax_torque.set_xlabel("time (s)")
    ax_torque.set_ylabel("Nm")
    ax_torque.grid(True, alpha=0.3)

    # --- Velocity residual ---
    draw_ring_shading_time(ax_vel, df)
    ax_vel.plot(t, smooth(df['vel_residual']),   color='teal', linewidth=1.5,
                label='residual')
    ax_vel.plot(t, df['cmd_v'],    'b--', linewidth=1, alpha=0.6,
                label='cmd v')
    ax_vel.plot(t, smooth(df['speed']), 'b-',  linewidth=1, alpha=0.8,
                label='actual v')
    ax_vel.set_title("Velocity Residual (actual − cmd)")
    ax_vel.set_xlabel("time (s)")
    ax_vel.set_ylabel("m/s")
    ax_vel.legend(fontsize=7, loc='lower right')
    ax_vel.grid(True, alpha=0.3)

    save_fig(fig, "exp4_dash")
    plot_trajectory(df)  # opens in separate window
    plt.show()


# =============================================================================
# Live mode
# =============================================================================

def plot_live(log_path):
    print(f"Live mode watching: {log_path}")
    print("Waiting for data... (Ctrl-C to stop)")

    fig = plt.figure(figsize=(18, 10))
    fig.suptitle(f"LIVE — {os.path.basename(log_path)}", fontsize=13)

    gs = gridspec.GridSpec(3, 2, figure=fig, hspace=0.55, wspace=0.38,
                           top=0.93, bottom=0.07)

    ax_angvel = fig.add_subplot(gs[0, :])
    ax_sink   = fig.add_subplot(gs[1, 0])
    ax_sdiff  = fig.add_subplot(gs[1, 1])
    ax_torque = fig.add_subplot(gs[2, 0])
    ax_vel    = fig.add_subplot(gs[2, 1])

    all_axes = [ax_angvel, ax_sink, ax_sdiff, ax_torque, ax_vel]

    state = {'last_size': -1, 'stale_count': 0, 'done': False}

    def update(_frame):
        if state['done']:
            return
        try:
            current_size = os.path.getsize(log_path)
        except OSError:
            return
        if current_size == state['last_size']:
            state['stale_count'] += 1
            if state['stale_count'] >= 5:
                state['done'] = True
                fig.suptitle(f"DONE — {os.path.basename(log_path)}",
                             fontsize=13, color='green')
                print("\nSimulation complete. Close window to exit.")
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

        # Angular velocity
        draw_ring_shading_time(ax_angvel, df)
        draw_ring_transitions(ax_angvel, df)
        ax_angvel.plot(t, df['cmd_omega'],          color='steelblue', linewidth=1.5,
                       label='cmd ω')
        ax_angvel.plot(t, smooth(df['yaw_rate']), color='crimson',   linewidth=1.5,
                       label='actual ω')
        ax_angvel.fill_between(t, df['cmd_omega'], smooth(df['yaw_rate']),
                               alpha=0.2, color='purple', label='ω error')
        ax_angvel.axhline(0, color='k', linestyle='--', alpha=0.4)
        ax_angvel.set_title("Angular Velocity: Commanded vs Actual")
        ax_angvel.set_xlabel("time (s)")
        ax_angvel.set_ylabel("rad/s")
        ax_angvel.legend(fontsize=7, loc='lower right')

        # Sinkage
        draw_ring_shading_time(ax_sink, df)
        for i, (lbl, col) in enumerate(zip(WHEEL_LABELS, WHEEL_COLORS)):
            ax_sink.plot(t, smooth(df[f'w{i}_sinkage']), color=col, linewidth=1, label=lbl)
        ax_sink.set_title("Per-Wheel Sinkage")
        ax_sink.set_xlabel("time (s)")
        ax_sink.set_ylabel("m")
        ax_sink.legend(fontsize=7, loc='upper left', bbox_to_anchor=(1.01, 1),
                       borderaxespad=0)

        # Sinkage diff
        draw_ring_shading_time(ax_sdiff, df)
        ax_sdiff.plot(t, smooth(df['sinkage_diff_lr']), color='purple', linewidth=1.5)
        ax_sdiff.fill_between(t, smooth(df['sinkage_diff_lr']), 0, alpha=0.15, color='purple')
        ax_sdiff.axhline(0, color='k', linestyle='--', alpha=0.4)
        ax_sdiff.set_title("Sinkage Diff (right − left)")
        ax_sdiff.set_xlabel("time (s)")
        ax_sdiff.set_ylabel("m")

        # Torque diff
        draw_ring_shading_time(ax_torque, df)
        ax_torque.plot(t, smooth(df['torque_diff_lr']), color='darkgreen', linewidth=1.5)
        ax_torque.fill_between(t, smooth(df['torque_diff_lr']), 0, alpha=0.15, color='darkgreen')
        ax_torque.axhline(0, color='k', linestyle='--', alpha=0.4)
        ax_torque.set_title("Torque Diff (right − left avg)")
        ax_torque.set_xlabel("time (s)")
        ax_torque.set_ylabel("Nm")

        # Velocity residual
        draw_ring_shading_time(ax_vel, df)
        ax_vel.plot(t, smooth(df['vel_residual']),   color='teal', linewidth=1.5,
                    label='residual')
        ax_vel.plot(t, df['cmd_v'],    'b--', linewidth=1, alpha=0.6,
                    label='cmd v')
        ax_vel.plot(t, smooth(df['speed']), 'b-',  linewidth=1, alpha=0.8,
                    label='actual v')
        ax_vel.set_title("Velocity Residual (actual − cmd)")
        ax_vel.set_xlabel("time (s)")
        ax_vel.set_ylabel("m/s")
        ax_vel.legend(fontsize=7, loc='lower right')

        fig.suptitle(
            f"LIVE — {os.path.basename(log_path)}"
            f"  |  t={t.iloc[-1]:.1f}s  |  {len(df)} rows",
            fontsize=13, color='darkred')
        fig.canvas.draw_idle()

    ani = animation.FuncAnimation(  # noqa: F841
        fig, update, interval=1000, cache_frame_data=False)
    plt.show()


# =============================================================================
# Entry point
# =============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Plot Experiment 4 — concentric stiffness rings")
    parser.add_argument('--log',  default=None,
                        help="Path to exp4_concentric.csv")
    parser.add_argument('--live', action='store_true',
                        help="Live dashboard: poll CSV every second while sim runs")
    args = parser.parse_args()

    os.makedirs(PLOTS_DIR, exist_ok=True)

    def resolve_log():
        if args.log:
            return args.log
        candidates = sorted(glob.glob(os.path.join(LOGS_DIR, "exp4_concentric*.csv")))
        if candidates:
            path = candidates[-1]
            print(f"No --log specified; using most recent: {path}")
            return path
        print(f"No exp4 log files found in {LOGS_DIR}")
        return None

    if args.live:
        log_path = resolve_log() or args.log
        if not log_path:
            print("Use --log path/to/exp4_concentric.csv")
            return
        plot_live(log_path)
    else:
        log_path = resolve_log()
        if not log_path or not os.path.exists(log_path):
            print(f"Log not found: {log_path}")
            return
        df = load_csv(log_path)
        if df is not None:
            plot_single(df)
            plot_trajectory(df)


if __name__ == '__main__':
    main()