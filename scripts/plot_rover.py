#!/usr/bin/env python3
"""
Real-time plotter for rover experiments.
- Stiffness CSV underlay on trajectory plot
- Predicted (commanded) vs actual body velocity (x direction)
- Predicted (commanded) vs actual wheel angular velocity
- Predicted (pre-change mean) vs actual torque per wheel
- Sinkage per wheel
- Heading drift

Usage:
    python3 plot_rover.py [--stiffness path/to/stiffness.csv] [--log path/to/log.csv]

Defaults:
    stiffness: <pkg>/scripts/stiffness_straight_line.csv
    log:       <pkg>/data_collection/straight_line_log.csv

Requires X11 forwarding: ssh -Y username@vm-ip
"""

import matplotlib
matplotlib.use('TkAgg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import pandas as pd
import numpy as np
import time
import os
import argparse

# =============================================================================
# Defaults
# =============================================================================
PKG_DIR   = os.environ.get("CHRONO_SIM_PKG_DIR",
                           os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
DEFAULT_LOG_PATH = os.path.join(PKG_DIR,
    "data_collection/logs/straight_line_log.csv")
DEFAULT_STIFFNESS_PATH = os.path.join(PKG_DIR,
    "scripts/maps/stiffness_straight_line.csv")

REFRESH_INTERVAL  = 0.5
WHEEL_LABELS      = ['FR(0)', 'RR(1)', 'FL(2)', 'RL(3)']
WHEEL_COLORS      = ['blue', 'red', 'cyan', 'orange']
CHANGE_LINE_X     = 3.0   # m, stiffness change line
GOAL_X            = 6.0   # m
CMD_WHEEL_VEL     = 10.0  # rad/s

# =============================================================================
# Helpers
# =============================================================================

def load_log(path):
    try:
        return pd.read_csv(path)
    except Exception:
        return None

def load_stiffness(path):
    try:
        return pd.read_csv(path)
    except Exception:
        return None

def build_stiffness_grid(df_stiff):
    xs = np.sort(df_stiff['x'].unique())
    ys = np.sort(df_stiff['y'].unique())
    grid = np.zeros((len(ys), len(xs)))
    lookup = {}
    for _, row in df_stiff.iterrows():
        lookup[(round(row['x'], 3), round(row['y'], 3))] = row['stiffness']
    for i, y in enumerate(ys):
        for j, x in enumerate(xs):
            grid[i, j] = lookup.get((round(x, 3), round(y, 3)), 0)
    return grid, xs, ys

# =============================================================================
# Main
# =============================================================================

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--log',       default=DEFAULT_LOG_PATH)
    parser.add_argument('--stiffness', default=DEFAULT_STIFFNESS_PATH)
    args = parser.parse_args()

    print(f"Log:       {args.log}")
    print(f"Stiffness: {args.stiffness}")
    print("Waiting for log file...")

    while not os.path.exists(args.log):
        time.sleep(0.5)
    print("Log found. Starting plot.")

    # Load stiffness map
    df_stiff = load_stiffness(args.stiffness)
    stiff_grid, stiff_xs, stiff_ys = None, None, None
    if df_stiff is not None:
        stiff_grid, stiff_xs, stiff_ys = build_stiffness_grid(df_stiff)
    else:
        print(f"Warning: could not load stiffness CSV from {args.stiffness}")

    # Set up figure
    fig = plt.figure(figsize=(16, 11))
    fig.suptitle("Rover Experiment — Real-Time Monitor", fontsize=13)
    gs = gridspec.GridSpec(3, 3, figure=fig, hspace=0.45, wspace=0.35)

    ax_traj   = fig.add_subplot(gs[0, :])
    ax_vel    = fig.add_subplot(gs[1, 0])
    ax_angvel = fig.add_subplot(gs[1, 1])
    ax_head   = fig.add_subplot(gs[1, 2])
    ax_torque = fig.add_subplot(gs[2, 0])
    ax_sink   = fig.add_subplot(gs[2, 1])
    ax_verr   = fig.add_subplot(gs[2, 2])

    plt.ion()
    plt.show()

    last_len         = 0
    predicted_torque = None
    cbar             = None

    while True:
        df = load_log(args.log)

        # Reload stiffness CSV on each refresh so module updates are visible
        df_stiff_new = load_stiffness(args.stiffness)
        if df_stiff_new is not None:
            df_stiff = df_stiff_new
            stiff_grid, stiff_xs, stiff_ys = build_stiffness_grid(df_stiff)

        if df is not None and len(df) > last_len:
            last_len = len(df)

            t    = df['time_s']
            px   = df['pos_x']
            py   = df['pos_y']
            velx = df['vel_x']
            verr = df['vel_error_x']
            head = df['heading_rad']
            zone = df['stiffness_zone']
            cmd_vel = df['cmd_v'].iloc[0]

            high_mask = zone == 'HIGH'
            low_mask  = zone == 'LOW'

            # Compute predicted torque once from pre-change steady state
            if low_mask.any() and predicted_torque is None:
                pre = df[high_mask]
                if len(pre) > 5:
                    predicted_torque = {
                        i: pre[f'w{i}_torque'].mean()
                        for i in range(4)
                    }

            # Time of stiffness change
            change_time = t[low_mask.idxmax()] if low_mask.any() else None

            # --- Trajectory (x vs y, rover moves in x) ---
            ax_traj.cla()
            ax_traj.set_title("Rover Trajectory (top view)")
            ax_traj.set_xlabel("x (m)  [travel direction]")
            ax_traj.set_ylabel("y (m)")

            if stiff_grid is not None:
                im = ax_traj.imshow(
                    stiff_grid,
                    extent=[stiff_xs.min(), stiff_xs.max(),
                            stiff_ys.min(), stiff_ys.max()],
                    origin='lower',
                    cmap='RdYlGn',
                    alpha=0.5,
                    aspect='auto',
                    vmin=stiff_grid.min(),
                    vmax=stiff_grid.max()
                )
                if cbar is None:
                    cbar = fig.colorbar(im, ax=ax_traj,
                                        fraction=0.02, pad=0.01)
                    cbar.set_label("Stiffness (N/m³)")

            ax_traj.plot(px, py, 'k-', linewidth=1.5, label='trajectory')
            if len(px) > 0:
                ax_traj.plot(px.iloc[-1], py.iloc[-1], 'ko', markersize=6)
            ax_traj.axvline(CHANGE_LINE_X, color='orange', linestyle='--',
                            linewidth=1.5, label='stiffness change (x=3m)')
            ax_traj.legend(fontsize=8, loc='upper left')
            if stiff_xs is not None:
                ax_traj.set_xlim(stiff_xs.min(), stiff_xs.max())
                ax_traj.set_ylim(stiff_ys.min(), stiff_ys.max())

            # --- Body velocity x: predicted vs actual ---
            ax_vel.cla()
            ax_vel.set_title("Body Velocity X")
            ax_vel.set_xlabel("time (s)")
            ax_vel.set_ylabel("m/s")
            ax_vel.plot(t, velx, 'b-', linewidth=1.5, label='actual')
            ax_vel.axhline(cmd_vel, color='g', linestyle='--',
                           linewidth=1.2, label='predicted (cmd)')
            if change_time is not None:
                ax_vel.axvline(change_time, color='orange',
                               linestyle=':', alpha=0.8, label='stiffness change')
            ax_vel.legend(fontsize=7)

            # --- Wheel angular velocity: predicted vs actual ---
            ax_angvel.cla()
            ax_angvel.set_title("Wheel Angular Velocity")
            ax_angvel.set_xlabel("time (s)")
            ax_angvel.set_ylabel("rad/s")
            for i, (lbl, col) in enumerate(zip(WHEEL_LABELS, WHEEL_COLORS)):
                ax_angvel.plot(t, df[f'w{i}_ang_vel'],
                               color=col, linewidth=1, label=f'actual {lbl}')
            ax_angvel.axhline(CMD_WHEEL_VEL, color='k', linestyle='--',
                              linewidth=1.2, label='predicted (cmd)')
            if change_time is not None:
                ax_angvel.axvline(change_time, color='orange',
                                  linestyle=':', alpha=0.8)
            ax_angvel.legend(fontsize=6)

            # --- Heading ---
            ax_head.cla()
            ax_head.set_title("Heading (yaw)")
            ax_head.set_xlabel("time (s)")
            ax_head.set_ylabel("rad")
            ax_head.plot(t, head, color='purple', linewidth=1.5,
                         label='actual')
            ax_head.axhline(0, color='k', linestyle='--',
                            alpha=0.5, label='predicted (0 = straight)')
            if change_time is not None:
                ax_head.axvline(change_time, color='orange',
                                linestyle=':', alpha=0.8)
            ax_head.legend(fontsize=7)

            # --- Torque: predicted (pre-change mean) vs actual ---
            ax_torque.cla()
            ax_torque.set_title("Wheel Torque")
            ax_torque.set_xlabel("time (s)")
            ax_torque.set_ylabel("Nm")
            for i, (lbl, col) in enumerate(zip(WHEEL_LABELS, WHEEL_COLORS)):
                ax_torque.plot(t, df[f'w{i}_torque'],
                               color=col, linewidth=1, label=f'actual {lbl}')
                if predicted_torque is not None:
                    ax_torque.axhline(predicted_torque[i], color=col,
                                      linestyle='--', linewidth=0.8, alpha=0.7)
            if predicted_torque is not None:
                ax_torque.plot([], [], 'k--', linewidth=0.8,
                               label='predicted (pre-change mean)')
            if change_time is not None:
                ax_torque.axvline(change_time, color='orange',
                                  linestyle=':', alpha=0.8,
                                  label='stiffness change')
            ax_torque.legend(fontsize=6)

            # --- Sinkage per wheel ---
            ax_sink.cla()
            ax_sink.set_title("Wheel Sinkage")
            ax_sink.set_xlabel("time (s)")
            ax_sink.set_ylabel("m")
            for i, (lbl, col) in enumerate(zip(WHEEL_LABELS, WHEEL_COLORS)):
                ax_sink.plot(t, df[f'w{i}_sinkage'],
                             color=col, linewidth=1, label=lbl)
            if change_time is not None:
                ax_sink.axvline(change_time, color='orange',
                                linestyle=':', alpha=0.8)
            ax_sink.legend(fontsize=7)

            # --- Velocity error x ---
            ax_verr.cla()
            ax_verr.set_title("Velocity Error X (actual - predicted)")
            ax_verr.set_xlabel("time (s)")
            ax_verr.set_ylabel("m/s")
            ax_verr.plot(t, verr, 'r-', linewidth=1.5)
            ax_verr.axhline(0, color='k', linestyle='--', alpha=0.5)
            ax_verr.fill_between(t, verr, 0,
                                 where=(verr < 0), alpha=0.2,
                                 color='red', label='slower than predicted')
            ax_verr.fill_between(t, verr, 0,
                                 where=(verr > 0), alpha=0.2,
                                 color='green', label='faster than predicted')
            if change_time is not None:
                ax_verr.axvline(change_time, color='orange',
                                linestyle=':', alpha=0.8)
            ax_verr.legend(fontsize=7)

            plt.pause(0.01)

        time.sleep(REFRESH_INTERVAL)

        if df is not None and len(df) > 0 and df['pos_x'].iloc[-1] >= GOAL_X:
            print("Rover reached goal. Final plots displayed.")
            plt.ioff()
            plt.show()
            break

if __name__ == '__main__':
    main()