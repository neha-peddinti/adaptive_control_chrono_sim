#!/usr/bin/env python3
"""
Interactive CSV inspector.
Lets you select columns and timestep ranges to inspect.

Usage:
    python3 inspect_csv.py [--log path/to/log.csv]
"""

import pandas as pd
import numpy as np
import argparse
import os
import sys

PKG_DIR   = os.environ.get("CHRONO_SIM_PKG_DIR",
                           os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
DEFAULT_LOG = os.path.join(PKG_DIR,
    "data_collection/logs/circle_experiment.csv")

def print_help():
    print("""
Commands:
  cols                        — list all column names
  head [n]                    — show first n rows (default 5)
  tail [n]                    — show last n rows (default 5)
  show <col1> <col2> ...      — show specific columns for all rows
  range <t_start> <t_end> <col1> <col2> ...
                              — show columns for timestep range
  step <t> <col1> <col2> ... — show columns at a specific timestep
  stats <col1> <col2> ...     — summary statistics for columns
  diff <col>                  — show how a column changes over time
  find <col> <min> <max>      — find rows where column is in range
  q / quit                    — exit
""")

def get_row_at_time(df, t):
    """Get the row closest to time t."""
    idx = (df['time_s'] - t).abs().idxmin()
    return df.loc[idx]

def get_rows_in_range(df, t_start, t_end):
    """Get rows where time_s is between t_start and t_end."""
    return df[(df['time_s'] >= t_start) & (df['time_s'] <= t_end)]

def format_row(row, cols):
    parts = []
    for col in cols:
        if col in row.index:
            val = row[col]
            if isinstance(val, float):
                parts.append(f"{col}: {val:.6f}")
            else:
                parts.append(f"{col}: {val}")
        else:
            parts.append(f"{col}: NOT FOUND")
    return "  |  ".join(parts)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--log', default=DEFAULT_LOG)
    args = parser.parse_args()

    if not os.path.exists(args.log):
        print(f"Log file not found: {args.log}")
        sys.exit(1)

    df = pd.read_csv(args.log)
    print(f"Loaded {len(df)} rows from {args.log}")
    print(f"Time range: {df['time_s'].min():.3f}s to {df['time_s'].max():.3f}s")
    print(f"Columns: {list(df.columns)}")
    print_help()

    while True:
        try:
            raw = input(">>> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting.")
            break

        if not raw:
            continue

        parts = raw.split()
        cmd = parts[0].lower()

        if cmd in ('q', 'quit', 'exit'):
            break

        elif cmd == 'cols':
            for i, col in enumerate(df.columns):
                print(f"  {i:2d}. {col}")

        elif cmd == 'head':
            n = int(parts[1]) if len(parts) > 1 else 5
            print(df.head(n).to_string())

        elif cmd == 'tail':
            n = int(parts[1]) if len(parts) > 1 else 5
            print(df.tail(n).to_string())

        elif cmd == 'show':
            if len(parts) < 2:
                print("Usage: show <col1> <col2> ...")
                continue
            cols = parts[1:]
            valid = [c for c in cols if c in df.columns]
            invalid = [c for c in cols if c not in df.columns]
            if invalid:
                print(f"Unknown columns: {invalid}")
            if valid:
                print(df[['time_s'] + valid].to_string())

        elif cmd == 'range':
            if len(parts) < 4:
                print("Usage: range <t_start> <t_end> <col1> <col2> ...")
                continue
            t_start = float(parts[1])
            t_end   = float(parts[2])
            cols    = parts[3:]
            valid   = [c for c in cols if c in df.columns]
            invalid = [c for c in cols if c not in df.columns]
            if invalid:
                print(f"Unknown columns: {invalid}")
            if valid:
                sub = get_rows_in_range(df, t_start, t_end)
                if len(sub) == 0:
                    print(f"No rows in range [{t_start}, {t_end}]")
                else:
                    print(sub[['time_s'] + valid].to_string())

        elif cmd == 'step':
            if len(parts) < 3:
                print("Usage: step <t> <col1> <col2> ...")
                continue
            t    = float(parts[1])
            cols = parts[2:]
            row  = get_row_at_time(df, t)
            print(f"\nt={row['time_s']:.3f}s:")
            print("  " + format_row(row, cols))
            print()

        elif cmd == 'stats':
            if len(parts) < 2:
                print("Usage: stats <col1> <col2> ...")
                continue
            cols  = parts[1:]
            valid = [c for c in cols if c in df.columns]
            if valid:
                print(df[valid].describe().to_string())

        elif cmd == 'diff':
            if len(parts) < 2:
                print("Usage: diff <col>")
                continue
            col = parts[1]
            if col not in df.columns:
                print(f"Unknown column: {col}")
                continue
            d = df[['time_s', col]].copy()
            d['delta'] = d[col].diff()
            d['rate']  = d['delta'] / d['time_s'].diff()
            print(d.to_string())

        elif cmd == 'find':
            if len(parts) < 4:
                print("Usage: find <col> <min> <max>")
                continue
            col = parts[1]
            lo  = float(parts[2])
            hi  = float(parts[3])
            if col not in df.columns:
                print(f"Unknown column: {col}")
                continue
            sub = df[(df[col] >= lo) & (df[col] <= hi)]
            print(f"Found {len(sub)} rows where {lo} <= {col} <= {hi}")
            print(sub[['time_s', col]].to_string())

        elif cmd == 'help':
            print_help()

        else:
            print(f"Unknown command: {cmd}. Type 'help' for options.")

if __name__ == '__main__':
    main()