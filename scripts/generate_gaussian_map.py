#!/usr/bin/env python3
"""
Generate a terrain stiffness map made of concentric stiffness bands.

The softest soil is at the center; stiffness steps up band by band moving
outward, and the outermost band continues to the map edge:

    band 0: rho in [0, w)       -> K_MIN
    band i: rho in [i*w, (i+1)*w) -> linearly spaced between K_MIN and K_MAX
    band N-1: rho >= (N-1)*w    -> K_MAX

where rho is the distance to the (seed-jittered) center and w is the band
width. Band edges are slightly smoothed with tanh (EDGE_WIDTH) so they are
not aliased by the grid.

Band width defaults to 2x the rover track width B, so a rover driving a circle
centered on a band boundary has its left and right wheels each well inside a
different band (B/2 from the boundary, 1.5B from the far edge).

Outputs (same x, y, stiffness CSV format read by VariableSoilParams):
  maps/band_map_seed_<seed>.csv   stiffness grid
  maps/band_map_seed_<seed>.png   image
  maps/band_map_seed_<seed>.json  center, boundaries, levels (for placing paths)
"""

import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


MAP_SIZE = 14.0          # meters (square, centered on origin)
RESOLUTION = 0.05        # m; must be well below the band width for the KDTree lookup
K_MIN = 1.0e6            # center band (softest)
K_MAX = 4.5e6            # outermost band (stiffest)
TRACK_WIDTH = 0.56       # m, matches TRACK_WIDTH in the experiment sources
NUM_BANDS = 5            # including the center disk and the outer band
EDGE_WIDTH = 0.05        # m, tanh smoothing scale of each band edge (~0.11 m 10-90%)
CENTER_JITTER = 0.3      # m, uniform jitter on the center


def band_layout(num_bands, band_width):
    boundaries = [band_width * (i + 1) for i in range(num_bands - 1)]
    levels = np.linspace(K_MIN, K_MAX, num_bands).tolist()
    return boundaries, levels


def stiffness_field(X, Y, center, boundaries, levels, edge_width):
    rho = np.hypot(X - center[0], Y - center[1])
    k = np.full_like(rho, levels[0], dtype=float)
    for b, lo, hi in zip(boundaries, levels[:-1], levels[1:]):
        k += (hi - lo) * 0.5 * (1.0 + np.tanh((rho - b) / edge_width))
    return k


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--track-width", type=float, default=TRACK_WIDTH)
    parser.add_argument("--band-width", type=float, help="radial width of each band (default: 2 * track_width)")
    parser.add_argument("--bands", type=int, default=NUM_BANDS)
    parser.add_argument("--edge-width", type=float, default=EDGE_WIDTH)
    parser.add_argument("--resolution", type=float, default=RESOLUTION)
    args = parser.parse_args()

    band_width = args.band_width or 2.0 * args.track_width
    boundaries, levels = band_layout(args.bands, band_width)

    output = args.output or Path(__file__).parent / "maps" / f"band_map_seed_{args.seed}.csv"
    output.parent.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(args.seed)
    center = [round(float(rng.uniform(-CENTER_JITTER, CENTER_JITTER)), 3),
              round(float(rng.uniform(-CENTER_JITTER, CENTER_JITTER)), 3)]

    half = MAP_SIZE / 2
    axis_vals = np.linspace(-half, half, round(MAP_SIZE / args.resolution) + 1)
    X, Y = np.meshgrid(axis_vals, axis_vals)
    K = stiffness_field(X, Y, center, boundaries, levels, args.edge_width)

    with output.open("w", newline="") as map_file:
        writer = csv.writer(map_file)
        for x, y, k in zip(X.ravel(), Y.ravel(), K.ravel()):
            writer.writerow((f"{x:.3f}", f"{y:.3f}", f"{k:.1f}"))

    meta = {
        "seed": args.seed, "map_size": MAP_SIZE, "resolution": args.resolution,
        "track_width": args.track_width, "band_width": band_width,
        "edge_width": args.edge_width, "center": center,
        "boundaries": [round(b, 3) for b in boundaries], "levels": levels,
    }
    output.with_suffix(".json").write_text(json.dumps(meta, indent=2))

    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(K, extent=(-half, half, -half, half), origin="lower",
                   cmap="viridis", interpolation="nearest", aspect="equal")
    fig.colorbar(im, ax=ax, label="Bekker K_phi")
    ax.plot(*center, "r+", ms=8)
    ax.set(title=f"Concentric stiffness bands (seed {args.seed})\n"
                 f"{args.bands} bands, band width={band_width:.2f} m",
           xlabel="X (m)", ylabel="Y (m)")
    image_path = output.with_suffix(".png")
    fig.savefig(image_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    print(f"Saved {K.size} points ({K.shape[1]} x {K.shape[0]}) to {output}")
    print(f"Saved image to {image_path} and band metadata to {output.with_suffix('.json')}")
    print(f"center={center}, band width={band_width:.3f} m, boundaries={[round(b, 2) for b in boundaries]}")
    print("Left/right contrast for a rover circling centered on each boundary:")
    for b in boundaries:
        pts = np.array([b - args.track_width / 2, b + args.track_width / 2])
        k_in, k_out = stiffness_field(center[0] + pts, np.full(2, center[1]), center,
                                      boundaries, levels, args.edge_width)
        print(f"  path radius {b:.2f} m: inner wheels {k_in:.3g}, outer wheels {k_out:.3g} "
              f"({k_out / k_in:.2f}x)")


if __name__ == "__main__":
    main()
