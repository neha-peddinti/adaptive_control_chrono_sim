#!/usr/bin/env python3
"""
Generate a random soil-firmness map for exp6 (same CSV format as maps/gaussian_map_seed_*.csv).

The field is Gaussian-filtered white noise with correlation length --patch
(m): patches are roughly 2-3x that across.  --sharpness > 0 pushes values
toward the two ends (loose / packed) so the map has distinct patches with
boundaries, instead of smooth hills.  Values are written as "raw" numbers in
the reference range of MapSoilConstants (include/sim_tools/StiffnessGridMap.h),
so raw = map_ref_min is fully loose (t = 0) and raw = map_ref_max is fully
packed (t = 1).

Usage:
    python3 scripts/generate_terrain_map.py --seed 0  --patch 0.4 --sharpness 6
    python3 scripts/generate_terrain_map.py --seed 42 --patch 0.4 --sharpness 6

Writes maps/patch_map_p<patch>_s<sharpness>_seed<seed>.csv and .png, and
prints how often the left and right wheels (0.56 m apart) would be on
different soil, which is what makes sinkage / traction asymmetric.
"""

import argparse
import os

import numpy as np
from scipy.ndimage import gaussian_filter
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PKG_DIR = os.path.abspath(os.environ.get(
    "CHRONO_SIM_PKG_DIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")))

# Must match MapSoilConstants in include/sim_tools/StiffnessGridMap.h
REF_MIN, REF_MAX = 1.0e6, 4.5e6
KPHI_SOFT, KPHI_PACKED = 2.0e5, 6.0e6
TRACK = 0.56   # m, left-right wheel separation


def make_field(n, spacing, patch, sharpness, rng):
    pad = int(np.ceil(3 * patch / spacing))
    noise = rng.standard_normal((n + 2 * pad, n + 2 * pad))
    f = gaussian_filter(noise, sigma=patch / spacing, mode="wrap")[pad:pad + n, pad:pad + n]
    f = (f - f.mean()) / f.std()
    if sharpness > 0:
        t = 1.0 / (1.0 + np.exp(-sharpness * f))          # sigmoid -> distinct patches
    else:
        lo, hi = np.percentile(f, [1, 99])
        t = np.clip((f - lo) / (hi - lo), 0, 1)
    return t


def asymmetry_stats(t, spacing, rng, samples=20000):
    """Level difference between points TRACK apart, random positions / headings."""
    n = t.shape[0]
    m = int(np.ceil(TRACK / spacing))
    i = rng.integers(m, n - m, samples)
    j = rng.integers(m, n - m, samples)
    th = rng.uniform(0, np.pi, samples)
    di = np.round(np.cos(th) * TRACK / 2 / spacing).astype(int)
    dj = np.round(np.sin(th) * TRACK / 2 / spacing).astype(int)
    return np.abs(t[i + di, j + dj] - t[i - di, j - dj])


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--patch", type=float, default=0.4,
                    help="correlation length (m); patches are ~2-3x this across")
    ap.add_argument("--sharpness", type=float, default=6.0,
                    help="0 = smooth field; larger = more distinct loose/packed patches")
    ap.add_argument("--size", type=float, default=10.0, help="map side length (m)")
    ap.add_argument("--spacing", type=float, default=0.1, help="grid spacing (m)")
    ap.add_argument("--name", default=None, help="output name (default from parameters)")
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    n = int(round(args.size / args.spacing)) + 1
    t = make_field(n, args.spacing, args.patch, args.sharpness, rng)
    coords = np.linspace(-args.size / 2, args.size / 2, n)
    raw = REF_MIN + t * (REF_MAX - REF_MIN)

    name = args.name or f"patch_map_p{args.patch:g}_s{args.sharpness:g}_seed{args.seed}"
    out_dir = os.path.join(PKG_DIR, "maps")
    os.makedirs(out_dir, exist_ok=True)
    csv_path = os.path.join(out_dir, name + ".csv")
    with open(csv_path, "w") as f:
        for jj, y in enumerate(coords):
            for ii, x in enumerate(coords):
                f.write(f"{x:.3f},{y:.3f},{raw[jj, ii]:.1f}\n")

    kphi = KPHI_SOFT * (KPHI_PACKED / KPHI_SOFT) ** t
    d = asymmetry_stats(t, args.spacing, np.random.default_rng(args.seed + 1))
    print(f"wrote {csv_path}  ({n}x{n}, {args.spacing} m grid)")
    print(f"  firmness level t: mean {t.mean():.2f}, "
          f"loose (t<0.2) {np.mean(t < 0.2) * 100:.0f}%, packed (t>0.8) {np.mean(t > 0.8) * 100:.0f}%")
    print(f"  left/right level difference across the {TRACK} m track: "
          f"median {np.median(d):.2f}, >0.3 in {np.mean(d > 0.3) * 100:.0f}%, "
          f">0.6 in {np.mean(d > 0.6) * 100:.0f}% of positions")

    fig, ax = plt.subplots(figsize=(5.5, 4.6))
    im = ax.imshow(kphi / 1e6, origin="lower", cmap="viridis", norm=matplotlib.colors.LogNorm(),
                   extent=[coords[0], coords[-1], coords[0], coords[-1]])
    fig.colorbar(im, ax=ax, label="Kphi (x1e6, physical)  — loose ... packed")
    ax.add_patch(plt.Rectangle((-0.48, -0.28), 0.97, 0.56, fill=False, ec="w", lw=1))
    ax.set_title(f"{name}\n(white box = rover footprint)", fontsize=9)
    ax.set_xlabel("X (m)"); ax.set_ylabel("Y (m)")
    fig.tight_layout(); fig.savefig(os.path.join(out_dir, name + ".png"), dpi=130)


if __name__ == "__main__":
    main()
