"""Shared constants and small I/O helpers for the baselines package."""

import csv
import json
import math
from pathlib import Path

import numpy as np
import yaml

PKG_ROOT = Path(__file__).resolve().parent.parent          # adaptive_control_chrono_sim/
CONFIG_DIR = PKG_ROOT / "baselines" / "configs"
RESULTS_ROOT = PKG_ROOT / "results" / "baselines"

# Rover geometry (must match RoverFactory / experiment sources)
WHEEL_RADIUS = 0.305   # m
TRACK_WIDTH = 0.56     # m

BASELINES = ("B0", "B1", "B2a", "B2b")
BASELINE_COLORS = {"B0": "#6b6b6b", "B1": "#1f77b4", "B2a": "#ff7f0e", "B2b": "#2ca02c"}
BASELINE_LABELS = {
    "B0": "B0 nominal",
    "B1": "B1 disturbance observer",
    "B2a": "B2a fixed slip model",
    "B2b": "B2b online slip model (RLS)",
}


def resolve(path):
    """Resolve a path relative to the package root."""
    p = Path(path).expanduser()
    return p if p.is_absolute() else PKG_ROOT / p


def load_yaml(path):
    with open(resolve(path)) as f:
        return yaml.safe_load(f)


def save_yaml(obj, path):
    with open(path, "w") as f:
        yaml.safe_dump(obj, f, sort_keys=False)


def save_json(obj, path):
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)


def load_json(path):
    with open(path) as f:
        return json.load(f)


def wrap_angle(a):
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def read_csv(path):
    """Read a CSV with a header row into a dict of float numpy arrays."""
    with open(path) as f:
        reader = csv.reader(f)
        header = next(reader)
        rows = [r for r in reader if r]
    data = np.array(rows, dtype=float) if rows else np.zeros((0, len(header)))
    return {name: data[:, i] for i, name in enumerate(header)}


class CsvLogger:
    """Row-by-row CSV writer that flushes every row, so logs can be tailed live."""

    def __init__(self, path):
        self.path = Path(path)
        self._f = open(self.path, "w", newline="")
        self._writer = None
        self._keys = None

    def write(self, row):
        if self._writer is None:
            self._keys = list(row.keys())
            self._writer = csv.writer(self._f)
            self._writer.writerow(self._keys)
        self._writer.writerow([_fmt(row[k]) for k in self._keys])
        self._f.flush()

    def close(self):
        self._f.close()


def _fmt(v):
    if isinstance(v, (float, np.floating)):
        return f"{float(v):.6g}"
    return v
