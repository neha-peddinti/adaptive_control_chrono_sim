"""
Loading and windowing of experiment logs for KNODE / DOB.

Only numpy is required (no pandas / torch), so this also runs on the system
Python.  Logs are the CSVs written by sim_tools/ExperimentLogger.h.

Conventions
-----------
  state    s = [v_fwd, v_lat, yaw_rate]       body-frame twist     (N, 3)
  input    u = [cmd_v, cmd_omega]             command after clamp  (N, 2)
  features z = proprioceptive signals         see FEATURE_SETS     (N, F)
  pose       = [pos_x, pos_y, heading_unwrapped]                   (N, 3)

Pose is never a model input (the network must not memorise where soft
terrain is); it is only used to score multi-step predictions.

Splits are by RUN (and by MAP), never by time window, so no run contributes
to more than one split:
  train : exp6 routes on TRAIN_MAP
  val   : exp6 routes on VAL_MAP   (a different stiffness field: tests spatial
          generalisation, and is used for early stopping)
  test  : exp3, exp3curve, exp4    (held out for the closed-loop comparison)
Calibration runs (exp6 on uniform soil, "_u<level>" in the name) are excluded.
"""

import glob
import os
import re
from dataclasses import dataclass, field

import numpy as np

PKG_DIR = os.environ.get("CHRONO_SIM_PKG_DIR",
                         os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
LOGS_DIR = os.path.join(os.path.abspath(PKG_DIR), "data_collection", "logs")

WHEEL_RADIUS = 0.305   # m   (must match the experiments)
TRACK_WIDTH  = 0.56    # m

# Raw map value -> firmness level t -> physical Kphi.  Must match
# MapSoilConstants in include/sim_tools/StiffnessGridMap.h.  (The logged
# kphi_* / level_* columns are already converted; this is for the raw files.)
MAP_REMAP = {"ref_min": 1.0e6, "ref_max": 4.5e6, "soft": 2.0e5, "packed": 6.0e6}


def remap_level(raw):
    m = MAP_REMAP
    return np.clip((np.asarray(raw) - m["ref_min"]) / (m["ref_max"] - m["ref_min"]), 0, 1)


def remap_kphi(raw):
    m = MAP_REMAP
    return m["soft"] * (m["packed"] / m["soft"]) ** remap_level(raw)


def kphi_to_level(kphi):
    """Inverse of the Kphi interpolation (for logs without level_* columns)."""
    m = MAP_REMAP
    return np.clip(np.log(np.asarray(kphi) / m["soft"]) / np.log(m["packed"] / m["soft"]), 0, 1)


# Current dataset: patch maps, stiffness + strength (2026-11-27).
# First dataset (stiffness only): "gaussian_map_seed_0" / "gaussian_map_seed_42".
TRAIN_MAP = "patch_map_p0.4_s6_seed0"
VAL_MAP   = "patch_map_p0.4_s6_seed42"

SPLIT_PATTERNS = {
    "train": [f"exp6_{TRAIN_MAP}_seed*.csv"],
    "val":   [f"exp6_{VAL_MAP}_seed*.csv"],
    "test":  ["exp3_kphi*.csv", "exp3curve_*.csv", "exp4_*.csv"],
}

# Feature sets.  "proprio" is what a real rover can measure (encoders, motor
# current -> torque) plus the twist estimate.  "privileged" adds mesh sinkage,
# which no real sensor gives; use it only as a labelled upper bound.
FEATURE_SETS = {
    "proprio": ["w0_torque", "w1_torque", "w2_torque", "w3_torque",
                "w0_ang_vel", "w1_ang_vel", "w2_ang_vel", "w3_ang_vel",
                "slip_left", "slip_right"],
    "privileged": ["w0_torque", "w1_torque", "w2_torque", "w3_torque",
                   "w0_ang_vel", "w1_ang_vel", "w2_ang_vel", "w3_ang_vel",
                   "slip_left", "slip_right",
                   "w0_sinkage", "w1_sinkage", "w2_sinkage", "w3_sinkage"],
}


@dataclass
class Run:
    path: str
    name: str
    group: str                 # exp0 ... exp5, exp3curve
    t: np.ndarray              # (N,)
    s: np.ndarray              # (N, 3) v_fwd, v_lat, yaw_rate
    u: np.ndarray              # (N, 2) cmd_v, cmd_omega
    pose: np.ndarray           # (N, 3) x, y, heading_unwrapped
    cols: dict = field(repr=False)   # every column, by name
    kphi: float = float("nan") # nominal Kphi (uniform runs) or kphi_high

    @property
    def dt(self):
        return float(np.median(np.diff(self.t)))

    def features(self, feature_set="proprio"):
        return np.stack([self.cols[c] for c in FEATURE_SETS[feature_set]], axis=1)

    def kphi_at_rover(self):
        """Per-row Kphi under the rover if the log has it, else the nominal value."""
        if "kphi_at_rover" in self.cols:
            return self.cols["kphi_at_rover"]
        return np.full(len(self.t), self.kphi)


def group_of(path):
    base = os.path.basename(path)
    if base.startswith("exp3curve"):
        return "exp3curve"
    m = re.match(r"(exp\d)", base)
    return m.group(1) if m else "other"


def load_run(path):
    """Load one CSV written by ExperimentLogger."""
    raw = np.genfromtxt(path, delimiter=",", names=True, dtype=None, encoding="utf-8")
    if raw.size < 2:
        raise ValueError(f"{path}: fewer than 2 rows")
    names = raw.dtype.names
    for required in ("v_fwd", "cmd_v", "heading_unwrapped", "w0_cmd_vel"):
        if required not in names:
            raise ValueError(f"{path}: missing column '{required}' — log predates "
                             "ExperimentLogger; re-collect it")
    cols = {n: np.asarray(raw[n]) for n in names}
    cols = {n: (v.astype(float) if v.dtype.kind in "iuf" else v) for n, v in cols.items()}

    # Longitudinal slip per side (m/s): wheel rim speed minus side ground speed.
    # Positive = wheels spin faster than the body moves (driving slip).
    v, w = cols["v_fwd"], cols["yaw_rate"]
    rim_left  = WHEEL_RADIUS * (cols["w0_ang_vel"] + cols["w2_ang_vel"]) / 2
    rim_right = WHEEL_RADIUS * (cols["w1_ang_vel"] + cols["w3_ang_vel"]) / 2
    cols["slip_left"]  = rim_left  - (v - w * TRACK_WIDTH / 2)
    cols["slip_right"] = rim_right - (v + w * TRACK_WIDTH / 2)

    kphi = float("nan")
    for key in ("kphi", "kphi_high"):
        if key in cols:
            kphi = float(cols[key][0])
            break

    return Run(
        path=path,
        name=os.path.splitext(os.path.basename(path))[0],
        group=group_of(path),
        t=cols["time_s"],
        s=np.stack([cols["v_fwd"], cols["v_lat"], cols["yaw_rate"]], axis=1),
        u=np.stack([cols["cmd_v"], cols["cmd_omega"]], axis=1),
        pose=np.stack([cols["pos_x"], cols["pos_y"], cols["heading_unwrapped"]], axis=1),
        cols=cols,
        kphi=kphi,
    )


def load_split(split, logs_dir=LOGS_DIR, verbose=True):
    """split: 'train', 'val' or 'test' (see SPLIT_PATTERNS)."""
    paths = sorted({p for pat in SPLIT_PATTERNS[split]
                    for p in glob.glob(os.path.join(logs_dir, pat))
                    if not re.search(r"_uk?\d", os.path.basename(p))})
    runs = []
    for p in paths:
        try:
            runs.append(load_run(p))
        except ValueError as e:
            if verbose:
                print(f"  skip: {e}")
    if verbose:
        dur = sum(r.t[-1] - r.t[0] for r in runs)
        print(f"{split}: {len(runs)} runs, {dur / 60:.1f} min of driving, from {logs_dir}")
    return runs


def revisit_mask(run, radius=0.4, min_gap_s=5.0, cell=0.1):
    """
    True where the rover body is within `radius` of a point it passed more
    than `min_gap_s` earlier, i.e. it is driving over soil it already
    compacted (SCM keeps ruts).  Deployment is mostly on fresh soil, so check
    this fraction stays small, or down-weight these samples.
    """
    x, y, t = run.pose[:, 0], run.pose[:, 1], run.t
    first_visit = {}
    r_cells = int(np.ceil(radius / cell))
    out = np.zeros(len(t), bool)
    for k in range(len(t)):
        ci, cj = int(np.floor(x[k] / cell)), int(np.floor(y[k] / cell))
        for di in range(-r_cells, r_cells + 1):
            for dj in range(-r_cells, r_cells + 1):
                tv = first_visit.get((ci + di, cj + dj))
                if tv is not None and t[k] - tv > min_gap_s and \
                        (di * cell) ** 2 + (dj * cell) ** 2 <= radius ** 2:
                    out[k] = True
                    break
            if out[k]:
                break
        first_visit.setdefault((ci, cj), t[k])
    return out


def load_glob(pattern, logs_dir=LOGS_DIR):
    return [load_run(p) for p in sorted(glob.glob(os.path.join(logs_dir, pattern)))]


# -----------------------------------------------------------------------------
# Windows for multiple-shooting training / multi-step evaluation
# -----------------------------------------------------------------------------

def windows(run, length_s, stride_s, feature_set=None, skip_start_s=3.0):
    """
    Cut a run into fixed-length windows.

    Returns dict of arrays with a leading window axis:
      s (W, L, 3), u (W, L, 2), pose (W, L, 3), t0 (W,), and z (W, L, F) if
      feature_set is given.  The first `skip_start_s` seconds (rover settling
      onto the soil) are skipped.
    """
    dt = run.dt
    L = int(round(length_s / dt)) + 1
    stride = max(1, int(round(stride_s / dt)))
    first = int(round(skip_start_s / dt))
    starts = np.arange(first, len(run.t) - L + 1, stride)
    if len(starts) == 0:
        return None
    idx = starts[:, None] + np.arange(L)[None, :]
    out = {"s": run.s[idx], "u": run.u[idx], "pose": run.pose[idx], "t0": run.t[starts]}
    if feature_set is not None:
        out["z"] = run.features(feature_set)[idx]
    return out


class Normalizer:
    """Per-channel standardisation, fitted on training data only."""

    def __init__(self, mean, std):
        self.mean = np.asarray(mean, float)
        self.std = np.maximum(np.asarray(std, float), 1e-8)

    @classmethod
    def fit(cls, arrays):
        x = np.concatenate([a.reshape(-1, a.shape[-1]) for a in arrays], axis=0)
        return cls(x.mean(axis=0), x.std(axis=0))

    def __call__(self, x):
        return (x - self.mean) / self.std

    def to_dict(self):
        return {"mean": self.mean.tolist(), "std": self.std.tolist()}
