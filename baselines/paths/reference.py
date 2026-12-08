"""Reference paths for the experiments.

A Path is a densely sampled curve parameterized by arc length s. Constructors:
  circle(center, radius, laps=2)                          -> E1, E2
  s_curve(center, length, amplitude, separation, laps=2)  -> E3 (one closed loop = 2 laps)
  figure8(center, lobe_radius, laps=2)                    -> E4 (one figure-8 = 2 laps)
"""

import math

import numpy as np
from scipy.interpolate import CubicSpline

from baselines.terrain.maps import band_center

SAMPLE_SPACING = 0.005  # m


class Path:
    def __init__(self, xy, name, lap_length=None, laps=1):
        xy = np.asarray(xy, float)
        step = np.hypot(*np.diff(xy, axis=0).T)
        xy = xy[np.concatenate([[True], step > 1e-9])]
        step = np.hypot(*np.diff(xy, axis=0).T)
        self.xy = xy
        self.s = np.concatenate([[0.0], np.cumsum(step)])
        self.length = float(self.s[-1])
        dx = np.gradient(xy[:, 0], self.s)
        dy = np.gradient(xy[:, 1], self.s)
        self.heading = np.unwrap(np.arctan2(dy, dx))
        self.curvature = np.gradient(self.heading, self.s)
        self.name = name
        self.laps = laps
        self.lap_length = lap_length or self.length

    # ---- queries ----
    def sample(self, s):
        s = np.clip(s, 0.0, self.length)
        x = np.interp(s, self.s, self.xy[:, 0])
        y = np.interp(s, self.s, self.xy[:, 1])
        h = np.interp(s, self.s, self.heading)
        k = np.interp(s, self.s, self.curvature)
        return x, y, h, k

    def start_pose(self):
        x, y, h, _ = self.sample(0.0)
        return float(x), float(y), float(h)

    def closest_point(self, p, s_hint=None, back=0.3, fwd=1.0):
        """Closest path point to p = (x, y).

        With s_hint, only s in [s_hint - back, s_hint + fwd] is searched, so the
        match cannot jump to another lap or across a figure-8 crossing.
        Returns (s, signed cross-track error [+ = left of path], path heading).
        """
        if s_hint is None:
            lo, hi = 0, len(self.s)
        else:
            lo = np.searchsorted(self.s, s_hint - back)
            hi = max(np.searchsorted(self.s, s_hint + fwd), lo + 1)
        seg = self.xy[lo:hi]
        i = lo + int(np.argmin((seg[:, 0] - p[0]) ** 2 + (seg[:, 1] - p[1]) ** 2))
        h = self.heading[i]
        dx, dy = p[0] - self.xy[i, 0], p[1] - self.xy[i, 1]
        cte = math.cos(h) * dy - math.sin(h) * dx
        return float(self.s[i]), float(cte), float(h)

    def ref_window(self, s0, horizon, dt, v):
        """Reference poses (3 x horizon) and twists (2 x horizon) for steps 1..horizon."""
        s = s0 + v * dt * np.arange(1, horizon + 1)
        x, y, h, k = self.sample(s)
        v_ref = np.where(s < self.length, v, 0.0)
        return np.vstack([x, y, h]), np.vstack([v_ref, v_ref * k])

    def lap_index(self, s):
        return np.minimum(np.floor(np.asarray(s) / self.lap_length), self.laps - 1).astype(int)


def _arc(center, radius, start_angle, sweep):
    n = max(2, int(abs(sweep) * radius / SAMPLE_SPACING))
    a = start_angle + np.linspace(0.0, sweep, n)
    return np.column_stack([center[0] + radius * np.cos(a), center[1] + radius * np.sin(a)])


def circle(center, radius, laps=2, start_angle=-math.pi / 2, ccw=True):
    """Circle starting at angle start_angle around center (default: bottom, heading +x)."""
    sweep = (1 if ccw else -1) * 2 * math.pi * laps
    return Path(_arc(center, radius, start_angle, sweep), "circle",
                lap_length=2 * math.pi * radius, laps=laps)


def figure8(center, lobe_radius, laps=2):
    """Two tangent circular lobes meeting at center; one full figure-8 = 2 laps (one per lobe)."""
    cx, cy = center
    R = lobe_radius
    pieces = []
    for _ in range(math.ceil(laps / 2)):
        pieces.append(_arc((cx + R, cy), R, math.pi, 2 * math.pi))   # right lobe, CCW
        pieces.append(_arc((cx - R, cy), R, 0.0, -2 * math.pi))      # left lobe, CW
    return Path(np.vstack(pieces), "figure8", lap_length=2 * math.pi * R, laps=laps)


def s_curve(center, length, amplitude, separation, laps=2):
    """Closed loop: an S leg out along +x, a turn, a mirrored S leg back, a turn.

    One full loop = 2 laps (out leg + turn = lap 1, back leg + turn = lap 2).
    """
    cx, cy = center
    L, A, w = length, amplitude, separation / 2.0
    xs = np.linspace(-L / 2, L / 2, 9)
    phase = 2 * math.pi * (xs + L / 2) / L
    out = np.column_stack([xs, w + A * np.sin(phase)])
    back = np.column_stack([xs[::-1], -w - A * np.sin(phase[::-1])])
    cap_r = np.array([[L / 2 + w, 0.0]])
    cap_l = np.array([[-L / 2 - w, 0.0]])
    knots = np.vstack([out, cap_r, back, cap_l, out[:1]])
    chord = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(knots, axis=0).T))])
    spline = CubicSpline(chord, knots, bc_type="periodic")
    t = np.linspace(0.0, chord[-1], int(chord[-1] / SAMPLE_SPACING * 1.2))
    loop = spline(t) + np.array([cx, cy])
    n_loops = math.ceil(laps / 2)
    xy = np.vstack([loop] + [loop[1:]] * (n_loops - 1))
    loop_len = float(np.sum(np.hypot(*np.diff(loop, axis=0).T)))
    return Path(xy, "s_curve", lap_length=loop_len / 2, laps=laps)


def _resolve_center(spec, stiffness_map):
    if isinstance(spec, str) and spec == "band_center":
        return band_center(stiffness_map)
    if isinstance(spec, dict) and "band_center_offset" in spec:
        c = band_center(stiffness_map)
        dx, dy = spec["band_center_offset"]
        return (c[0] + dx, c[1] + dy)
    return tuple(spec)


def path_from_config(cfg, stiffness_map):
    cfg = dict(cfg)
    kind = cfg.pop("type")
    cfg["center"] = _resolve_center(cfg.get("center", (0.0, 0.0)), stiffness_map)
    builders = {"circle": circle, "figure8": figure8, "s_curve": s_curve}
    if kind not in builders:
        raise ValueError(f"unknown path type {kind!r}")
    return builders[kind](**cfg)
