#!/usr/bin/env python3
"""
Generate a terrain stiffness map with overlapping Gaussians.
Can specify random seed.
"""

import argparse
import csv
import math
import random
from pathlib import Path

import matplotlib.pyplot as plt


MAP_SIZE = 10.0 # meters
RESOLUTION = 0.1 # ~ 100 x 100 grid
GAUSSIAN_COUNT = 40
BASE_STIFFNESS = 2.5e6
AMPLITUDE_RANGE = 0.75e6
MIN_STIFFNESS = 0.5e6
MAX_STIFFNESS = 5.0e6


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    output = args.output or Path(__file__).parent / "maps" / f"gaussian_map_seed_{args.seed}.csv"
    output.parent.mkdir(parents=True, exist_ok=True)

    rng = random.Random(args.seed)
    half_size = MAP_SIZE / 2
    gaussians = []
    for i in range(GAUSSIAN_COUNT):
        angle = rng.uniform(0, math.tau) # random orientation
        # randomize center pos, std on both axes, orientation, and amplitude of each Gaussian
        gaussians.append((
            rng.uniform(-half_size, half_size),
            rng.uniform(-half_size, half_size),
            rng.uniform(0.5, 1.8),
            rng.uniform(0.5, 1.8),
            math.cos(angle),
            math.sin(angle),
            rng.uniform(-AMPLITUDE_RANGE, AMPLITUDE_RANGE),
        ))

    steps = round(MAP_SIZE / RESOLUTION)
    grid = []
    with output.open("w", newline="") as map_file:
        writer = csv.writer(map_file)
        for iy in range(steps + 1):
            y = -half_size + iy * RESOLUTION
            row = []
            for ix in range(steps + 1):
                x = -half_size + ix * RESOLUTION
                stiffness = BASE_STIFFNESS
                for cx, cy, sx, sy, cos_angle, sin_angle, amplitude in gaussians:
                    dx, dy = x - cx, y - cy
                    along = cos_angle * dx + sin_angle * dy
                    across = -sin_angle * dx + cos_angle * dy
                    exponent = -0.5 * ((along / sx) ** 2 + (across / sy) ** 2)
                    stiffness += amplitude * math.exp(exponent)

                stiffness = min(MAX_STIFFNESS, max(MIN_STIFFNESS, stiffness))
                writer.writerow((f"{x:.3f}", f"{y:.3f}", f"{stiffness:.1f}"))
                row.append(stiffness)
            grid.append(row)

    image, axis = plt.subplots()
    plot = axis.imshow(
        grid,
        extent=(-half_size, half_size, -half_size, half_size),
        origin="lower",
        cmap="viridis",
        interpolation="nearest",
        aspect="equal",
    )
    image.colorbar(plot, ax=axis, label="Bekker K_phi")
    axis.set(title=f"Gaussian terrain stiffness (seed {args.seed})", xlabel="X (m)", ylabel="Y (m)")
    image_path = output.with_suffix(".png")
    image.savefig(image_path, dpi=150, bbox_inches="tight")
    plt.close(image)

    low_count = sum(value < 1.0e6 for row in grid for value in row)
    point_count = (steps + 1) ** 2
    print(f"Saved {steps + 1} x {steps + 1} points to {output} (seed {args.seed})")
    print(f"Saved map image to {image_path}")
    print(f"Below 1.0e6: {low_count}/{point_count} points ({100 * low_count / point_count:.1f}%)")


if __name__ == "__main__":
    main()
