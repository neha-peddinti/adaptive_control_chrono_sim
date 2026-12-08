"""Load stiffness maps written by scripts/generate_gaussian_map.py and draw them.

A map is the CSV grid (x, y, kphi) read by the C++ VariableSoilParams, plus an
optional JSON sidecar with the band layout (center, boundaries, levels).
"""

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from baselines.common import load_json, resolve


@dataclass
class StiffnessMap:
    path: Path
    xs: np.ndarray            # unique x values (ascending)
    ys: np.ndarray            # unique y values (ascending)
    kphi: np.ndarray          # shape (len(ys), len(xs))
    meta: dict = field(default_factory=dict)

    @property
    def name(self):
        return self.path.stem

    @property
    def extent(self):
        return (self.xs[0], self.xs[-1], self.ys[0], self.ys[-1])


def load_map(csv_path):
    csv_path = resolve(csv_path)
    data = np.loadtxt(csv_path, delimiter=",")
    xs = np.unique(data[:, 0])
    ys = np.unique(data[:, 1])
    if len(xs) * len(ys) != len(data):
        raise ValueError(f"{csv_path} is not a full regular grid")
    order = np.lexsort((data[:, 0], data[:, 1]))     # y-major, x-minor
    kphi = data[order, 2].reshape(len(ys), len(xs))
    json_path = csv_path.with_suffix(".json")
    meta = load_json(json_path) if json_path.exists() else {}
    return StiffnessMap(csv_path, xs, ys, kphi, meta)


def kphi_at(m, x, y):
    """Nearest-grid-point stiffness (same rule as the sim's KDTree lookup)."""
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    ix = np.clip(np.rint((x - m.xs[0]) / (m.xs[1] - m.xs[0])).astype(int), 0, len(m.xs) - 1)
    iy = np.clip(np.rint((y - m.ys[0]) / (m.ys[1] - m.ys[0])).astype(int), 0, len(m.ys) - 1)
    return m.kphi[iy, ix]


def band_center(m):
    return tuple(m.meta.get("center", (0.0, 0.0)))


def render_map(ax, m, cmap="viridis", alpha=1.0, colorbar=True):
    im = ax.imshow(m.kphi, extent=m.extent, origin="lower", cmap=cmap,
                   interpolation="nearest", aspect="equal", alpha=alpha)
    if colorbar:
        ax.figure.colorbar(im, ax=ax, label="Bekker $K_\\phi$", shrink=0.8)
    ax.set(xlabel="x (m)", ylabel="y (m)")
    return im
