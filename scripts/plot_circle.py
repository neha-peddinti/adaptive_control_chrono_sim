#!/usr/bin/env python3
"""
Real-time plotter for circle trajectory experiment.

Usage:
    python3 plot_circle.py [--log path/to/log.csv] [--stiffness path/to/stiffness.csv]

Requires X11 forwarding: ssh -Y username@vm-ip
"""

import matplotlib
matplotlib.use('TkAgg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.widgets import Button
import pandas as pd
import numpy as np
import time
import os
import argparse
from datetime import datetime

PKG_DIR   = os.environ.get("CHRONO_SIM_PKG_DIR",
                           os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
DEFAULT_LOG_PATH = os.path.join(PKG_DIR,
    "data_collection/logs/circle_experiment.csv")
DEFAULT_STIFFNESS_PATH = os.path.join(PKG_DIR,
    "scripts/maps/stiffness_straight_line.csv")
PLOTS_DIR = os.path.join(PKG_DIR,
    "data_collection/plots")

REFRESH_INTERVAL = 0.5
# Corrected: 0,2 are left wheels (positive y), 1,3 are right wheels (negative y)
WHEEL_LABELS  = ['FL(0)', 'FR(1)', 'RL(2)', 'RR(3)']
WHEEL_COLORS  = ['blue', 'red', 'cyan', 'orange']
CIRCLE_RADIUS = 2.0
LAP_LENGTH    = 2.0 * np.pi * CIRCLE_RADIUS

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
    lookup = {(round(r['x'], 3), round(r['y'], 3)): r['stiffness']
              for _, r in df_stiff.iterrows()}
    for i, y in enumerate(ys):
        for j, x in enumerate(xs):
            grid[i, j] = lookup.get((round(x, 3), round(y, 3)), 0)
    return grid, xs, ys

def ideal_circle(radius=CIRCLE_RADIUS, n=360):
    angles = np.linspace(0, 2 * np.pi, n)
    return radius * np.cos(angles), radius * np.sin(angles)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--log',       default=DEFAULT_LOG_PATH)
    parser.add_argument('--stiffness', default=DEFAULT_STIFFNESS_PATH)
    args = parser.parse_args()

    os.makedirs(PLOTS_DIR, exist_ok=True)

    print(f"Log:       {args.log}")
    print("Waiting for log file...")
    while not os.path.exists(args.log):
        time.sleep(0.5)
    print("Log found. Starting plot.")

    df_stiff = load_stiffness(args.stiffness)
    stiff_grid, stiff_xs, stiff_ys = None, None, None
    if df_stiff is not None:
        stiff_grid, stiff_xs, stiff_ys = build_stiffness_grid(df_stiff)
    else:
        print(f"Warning: stiffness CSV not found at {args.stiffness}. No underlay.")

    fig = plt.figure(figsize=(16, 12))
    fig.suptitle("Circle Trajectory Experiment — Real-Time Monitor", fontsize=13)

    gs = gridspec.GridSpec(3, 3, figure=fig,
                           hspace=0.45, wspace=0.35,
                           top=0.93, bottom=0.10)

    ax_traj   = fig.add_subplot(gs[0, :])
    ax_err    = fig.add_subplot(gs[1, 0])
    ax_vel    = fig.add_subplot(gs[1, 1])
    ax_angvel = fig.add_subplot(gs[1, 2])
    ax_torque = fig.add_subplot(gs[2, 0])
    ax_sink   = fig.add_subplot(gs[2, 1])
    ax_head   = fig.add_subplot(gs[2, 2])

    ax_btn   = fig.add_axes([0.45, 0.02, 0.12, 0.04])
    btn_save = Button(ax_btn, 'Save Plot')

    def save_plot(event):
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        save_path = os.path.join(PLOTS_DIR, f"circle_{timestamp}.png")
        fig.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Plot saved to {save_path}")

    btn_save.on_clicked(save_plot)

    plt.ion()
    plt.show()

    last_len = 0
    cbar     = None

    while True:
        df = load_log(args.log)

        df_stiff_new = load_stiffness(args.stiffness)
        if df_stiff_new is not None:
            df_stiff = df_stiff_new
            stiff_grid, stiff_xs, stiff_ys = build_stiffness_grid(df_stiff)

        if df is not None and len(df) > last_len:
            last_len = len(df)

            t        = df['time_s']
            px       = df['pos_x']
            py       = df['pos_y']
            ideal_x  = df['ideal_x']
            ideal_y  = df['ideal_y']
            traj_err = df['trajectory_error']
            vel_lin  = df['speed']
            cmd_vel  = df['cmd_v'].iloc[0]
            head     = df['heading_rad']
            arc      = df['arc_length']

            # --- Trajectory ---
            ax_traj.cla()
            ax_traj.set_title("Rover Trajectory vs Ideal Circle")
            ax_traj.set_xlabel("x (m)")
            ax_traj.set_ylabel("y (m)")
            ax_traj.set_aspect('equal')

            if stiff_grid is not None:
                im = ax_traj.imshow(
                    stiff_grid,
                    extent=[stiff_xs.min(), stiff_xs.max(),
                            stiff_ys.min(), stiff_ys.max()],
                    origin='lower', cmap='RdYlGn', alpha=0.4,
                    aspect='auto',
                    vmin=stiff_grid.min(), vmax=stiff_grid.max()
                )
                if cbar is None:
                    cbar = fig.colorbar(im, ax=ax_traj,
                                        fraction=0.02, pad=0.01)
                    cbar.set_label("Stiffness (N/m³)")

            ix, iy = ideal_circle(CIRCLE_RADIUS)
            ax_traj.plot(ix, iy, 'g--', linewidth=1.5,
                         label='ideal (rigid terrain)')
            ax_traj.plot(px, py, 'k-', linewidth=1.5, label='actual')
            if len(px) > 0:
                ax_traj.plot(px.iloc[-1], py.iloc[-1], 'ko', markersize=6)
                ax_traj.plot(px.iloc[0],  py.iloc[0],  'gs',
                             markersize=6, label='start')

            step = max(1, len(px) // 20)
            for i in range(0, len(px), step):
                ax_traj.plot([px.iloc[i], ideal_x.iloc[i]],
                             [py.iloc[i], ideal_y.iloc[i]],
                             'r-', alpha=0.3, linewidth=0.8)

            ax_traj.legend(fontsize=8, loc='upper right')
            margin = CIRCLE_RADIUS + 1.0
            ax_traj.set_xlim(-margin, margin)
            ax_traj.set_ylim(-margin, margin)

            # --- Trajectory error ---
            ax_err.cla()
            ax_err.set_title("Trajectory Error")
            ax_err.set_xlabel("time (s)")
            ax_err.set_ylabel("m")
            ax_err.plot(t, traj_err, 'r-', linewidth=1.5)
            ax_err.fill_between(t, traj_err, alpha=0.2, color='red')
            ax_err.axhline(0, color='k', linestyle='--', alpha=0.5)
            ax_err.set_ylim(bottom=0)

            # --- Linear velocity ---
            ax_vel.cla()
            ax_vel.set_title("Linear Velocity")
            ax_vel.set_xlabel("time (s)")
            ax_vel.set_ylabel("m/s")
            ax_vel.plot(t, vel_lin, 'b-', linewidth=1.5, label='actual')
            ax_vel.axhline(cmd_vel, color='g', linestyle='--',
                           linewidth=1.2, label='predicted (cmd)')
            ax_vel.legend(fontsize=7)

            # --- Wheel angular velocity ---
            ax_angvel.cla()
            ax_angvel.set_title("Wheel Angular Velocity")
            ax_angvel.set_xlabel("time (s)")
            ax_angvel.set_ylabel("rad/s")
            for i, (lbl, col) in enumerate(zip(WHEEL_LABELS, WHEEL_COLORS)):
                ax_angvel.plot(t, df[f'w{i}_ang_vel'],
                               color=col, linewidth=1, label=lbl)
            ax_angvel.legend(fontsize=6)

            # --- Torque ---
            ax_torque.cla()
            ax_torque.set_title("Wheel Torque")
            ax_torque.set_xlabel("time (s)")
            ax_torque.set_ylabel("Nm")
            for i, (lbl, col) in enumerate(zip(WHEEL_LABELS, WHEEL_COLORS)):
                ax_torque.plot(t, df[f'w{i}_torque'],
                               color=col, linewidth=1, label=lbl)
            ax_torque.legend(fontsize=6)

            # --- Sinkage ---
            ax_sink.cla()
            ax_sink.set_title("Wheel Sinkage")
            ax_sink.set_xlabel("time (s)")
            ax_sink.set_ylabel("m")
            for i, (lbl, col) in enumerate(zip(WHEEL_LABELS, WHEEL_COLORS)):
                ax_sink.plot(t, df[f'w{i}_sinkage'],
                             color=col, linewidth=1, label=lbl)
            ax_sink.legend(fontsize=7)

            # --- Heading ---
            ax_head.cla()
            ax_head.set_title("Heading (yaw)")
            ax_head.set_xlabel("time (s)")
            ax_head.set_ylabel("rad")
            ax_head.plot(t, head, color='purple', linewidth=1.5,
                         label='actual')
            # Ideal: start at pi/2 (facing +y at (R,0)), increase by arc/R
            ideal_head = np.pi / 2.0 + arc / CIRCLE_RADIUS
            ax_head.plot(t, ideal_head, 'g--', linewidth=1.2, label='ideal')
            ax_head.legend(fontsize=7)

            plt.pause(0.01)

        time.sleep(REFRESH_INTERVAL)

        if df is not None and len(df) > 0:
            if df['arc_length'].iloc[-1] >= LAP_LENGTH:
                print("Full lap complete. Final plots shown.")
                plt.ioff()
                plt.show()
                break

if __name__ == '__main__':
    main()