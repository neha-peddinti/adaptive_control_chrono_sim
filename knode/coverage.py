#!/usr/bin/env python3
"""
Check how well the collected exp6 routes cover the map and the inputs.

Run after a pilot batch to decide whether to collect more (and of what):

    python3 -m knode.coverage                 # train + val splits
    python3 -m knode.coverage --split train

Reports, per split:
  * spatial coverage: fraction of the map's usable area visited (0.5 m cells)
  * stiffness coverage: Kphi under the wheels vs the map's distribution
  * command coverage: (cmd_v, cmd_omega) and achieved (v_fwd, yaw_rate)
  * re-traversal: fraction of samples driven over the rover's own earlier ruts
Plot: data_collection/plots/knode/coverage_<split>.png
"""

import argparse
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from knode import data

PLOTS_DIR = os.path.join(os.path.abspath(data.PKG_DIR), "data_collection", "plots", "knode")


def load_map(name):
    path = os.path.join(os.path.abspath(data.PKG_DIR), "maps", name + ".csv")
    a = np.genfromtxt(path, delimiter=",")
    a = a[~np.isnan(a).any(axis=1)]
    xs, ys = np.unique(a[:, 0]), np.unique(a[:, 1])
    grid = np.full((len(ys), len(xs)), np.nan)
    grid[np.searchsorted(ys, a[:, 1]), np.searchsorted(xs, a[:, 0])] = data.remap_kphi(a[:, 2])
    return xs, ys, grid


def report(split):
    runs = data.load_split(split)
    if not runs:
        print(f"  no {split} runs yet")
        return
    map_name = data.TRAIN_MAP if split == "train" else data.VAL_MAP
    xs, ys, grid = load_map(map_name)

    total_s = sum(r.t[-1] - r.t[0] for r in runs)
    path_m = sum(np.sum(np.hypot(np.diff(r.pose[:, 0]), np.diff(r.pose[:, 1]))) for r in runs)
    pos = np.concatenate([r.pose[:, :2] for r in runs])
    k_wheels = np.concatenate([np.concatenate([r.cols[f"kphi_w{i}"] for i in range(4)])
                               for r in runs])
    u = np.concatenate([r.u for r in runs])
    s = np.concatenate([r.s for r in runs])
    revisit = np.concatenate([data.revisit_mask(r) for r in runs])
    modes = np.concatenate([r.cols["mode"] for r in runs]).astype(int)

    # spatial coverage over the usable area (inside 1 m of the edge)
    cell = 0.5
    edges_x = np.arange(xs[0] + 1.0, xs[-1] - 1.0 + 1e-9, cell)
    edges_y = np.arange(ys[0] + 1.0, ys[-1] - 1.0 + 1e-9, cell)
    H, _, _ = np.histogram2d(pos[:, 0], pos[:, 1], bins=[edges_x, edges_y])
    covered = np.mean(H > 0)

    kq = np.percentile(grid, [0, 5, 50, 95, 100])
    wq = np.percentile(k_wheels, [0, 5, 50, 95, 100])
    print(f"\n[{split}] map {map_name}: {len(runs)} runs, {total_s / 60:.1f} min, {path_m:.0f} m driven")
    print(f"  usable area visited (0.5 m cells): {100 * covered:.0f}%")
    print(f"  Kphi map    p0/5/50/95/100: " + " ".join(f"{v / 1e6:.2f}" for v in kq) + " (x1e6)")
    print(f"  Kphi wheels p0/5/50/95/100: " + " ".join(f"{v / 1e6:.2f}" for v in wq) + " (x1e6)")
    print(f"  cmd_v  range {u[:, 0].min():.2f}..{u[:, 0].max():.2f} m/s, "
          f"cmd_omega {u[:, 1].min():.2f}..{u[:, 1].max():.2f} rad/s")
    print(f"  modes: tracking {100 * np.mean(modes == 0):.0f}%, excursion "
          f"{100 * np.mean(modes == 1):.0f}%, recentre {100 * np.mean(modes == 2):.0f}%")
    print(f"  driving over own earlier ruts: {100 * revisit.mean():.0f}% of samples")
    ended_early = [r.name for r in runs if r.t[-1] < 0.95 * max(q.t[-1] for q in runs)]
    if ended_early:
        print(f"  runs that ended early (left map / stuck): {', '.join(ended_early)}")

    fig, ax = plt.subplots(1, 3, figsize=(16, 4.8))
    im = ax[0].imshow(grid / 1e6, origin="lower", extent=[xs[0], xs[-1], ys[0], ys[-1]],
                      cmap="viridis")
    for r in runs:
        ax[0].plot(r.pose[:, 0], r.pose[:, 1], lw=0.7, color="w", alpha=0.8)
    ax[0].set_title(f"{split}: {len(runs)} routes on {map_name}\n"
                    f"{100 * covered:.0f}% of usable area visited")
    fig.colorbar(im, ax=ax[0], label="Kphi (x1e6)")

    bins = np.geomspace(min(grid.min(), k_wheels.min()), max(grid.max(), k_wheels.max()), 30) / 1e6
    ax[1].hist(grid.ravel() / 1e6, bins=bins, density=True, alpha=0.5, label="map")
    ax[1].hist(k_wheels / 1e6, bins=bins, density=True, alpha=0.5, label="under wheels")
    ax[1].set_xscale("log")
    ax[1].set_xlabel("Kphi (x1e6, physical)"); ax[1].set_title("stiffness coverage"); ax[1].legend()

    ax[2].plot(u[::5, 0], u[::5, 1], ".", ms=1, alpha=0.3, label="command")
    ax[2].plot(s[::5, 0], s[::5, 2], ".", ms=1, alpha=0.3, label="achieved")
    ax[2].set_xlabel("v (m/s)"); ax[2].set_ylabel("omega (rad/s)")
    ax[2].set_title("command / response coverage"); ax[2].legend(markerscale=10)
    for a in ax[1:]:
        a.grid(True, alpha=0.3)
    fig.tight_layout()
    os.makedirs(PLOTS_DIR, exist_ok=True)
    out = os.path.join(PLOTS_DIR, f"coverage_{split}.png")
    fig.savefig(out, dpi=120)
    print(f"  plot: {out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", choices=["train", "val", "both"], default="both")
    args = ap.parse_args()
    for split in (["train", "val"] if args.split == "both" else [args.split]):
        report(split)


if __name__ == "__main__":
    main()
