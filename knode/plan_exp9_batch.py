#!/usr/bin/env python3
"""
Pick placements for the exp9 batch (several straight lines, circles and
figure-eights across the validation map) and write knode/exp9_batch_plan.csv.

Placements are chosen BEFORE any run, from the map alone:
  * the whole path stays >= EDGE_MARGIN from the map edge,
  * paths of the same shape do not overlap (min clearance CLEARANCE),
  * among random candidates, keep the ones with the most terrain variety
    along the path: spread of firmness, left/right firmness difference, and
    both loose and packed soil present.
The example plotted for each shape is the placement with the highest variety
score (fixed here, not chosen after seeing the results).

Usage:  ~/knode-venv/bin/python -m knode.plan_exp9_batch [--seed 0]
"""

import argparse
import csv
import os

import numpy as np

from knode import data
from knode.shape_figures import load_map

HERE = os.path.dirname(os.path.abspath(__file__))
PLAN = os.path.join(HERE, "exp9_batch_plan.csv")
EDGE_MARGIN = 1.2      # m from the map edge (rover may deviate from the path)
CLEARANCE = 0.6        # m between paths of the same shape
HALF_TRACK = 0.28      # m, wheel offset from the centreline
T_SETTLE = 3.0         # s, not scored

# shape: (count, size, v_ref, scored seconds)
SPEC = {
    "straight": (8, None, 0.25, 10.0),   # size = length, set from v * duration
    "circle":   (4, 0.8,  0.25, 40.0),   # radius; 2 laps = 2*2*pi*0.8 = 10.05 m = 40 s
    "figure8":  (3, 1.0,  0.28, 45.0),   # loop radius; 2 loops = 12.57 m = 44.9 s
}


def path_points(shape, x, y, h, size, ds=0.05):
    if shape == "straight":
        s = np.arange(0, size + ds, ds)
        lx, ly = s, 0 * s
    else:
        n = int(np.ceil(2 * np.pi * size / ds))
        p = 2 * np.pi * np.arange(n) / n
        lx, ly = size * np.sin(p), size - size * np.cos(p)
        if shape == "figure8":
            lx, ly = np.r_[lx, size * np.sin(p)], np.r_[ly, -size + size * np.cos(p)]
    c, s_ = np.cos(h), np.sin(h)
    P = np.c_[x + c * lx - s_ * ly, y + s_ * lx + c * ly]
    T = np.gradient(P, axis=0)
    T /= np.linalg.norm(T, axis=1, keepdims=True)
    N = np.c_[-T[:, 1], T[:, 0]]           # left normal
    return P, N


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--candidates", type=int, default=4000)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)

    raw = np.loadtxt(os.path.join(data.PKG_DIR, "maps", data.VAL_MAP + ".csv"), delimiter=",")
    xs, ys = np.unique(raw[:, 0]), np.unique(raw[:, 1])
    level = data.remap_level(raw[:, 2]).reshape(len(ys), len(xs))
    lo, hi = xs[0] + EDGE_MARGIN, xs[-1] - EDGE_MARGIN

    def lv(P):
        i = np.clip(np.round((P[:, 1] - ys[0]) / (ys[1] - ys[0])).astype(int), 0, len(ys) - 1)
        j = np.clip(np.round((P[:, 0] - xs[0]) / (xs[1] - xs[0])).astype(int), 0, len(xs) - 1)
        return level[i, j]

    rows = []
    for shape, (count, size, v, secs) in SPEC.items():
        dur = T_SETTLE + secs
        if shape == "straight":
            size = round(v * dur + 0.25, 2)        # reference covers v*dur; small spare
        cands = []
        for _ in range(args.candidates):
            x, y = rng.uniform(lo, hi, 2)
            h = rng.uniform(-np.pi, np.pi)
            P, N = path_points(shape, x, y, h, size)
            if P.min() < lo or P.max() > hi:
                continue
            left, right = lv(P + HALF_TRACK * N), lv(P - HALF_TRACK * N)
            mean = (left + right) / 2
            dlr = np.abs(right - left)
            score = (mean.std() + np.mean(dlr > 0.3)
                     + 0.5 * (np.mean(mean < 0.33) > 0.1) + 0.5 * (np.mean(mean > 0.67) > 0.1))
            cands.append((score, x, y, h, P, mean, dlr))
        cands.sort(key=lambda c: -c[0])
        chosen = []
        for c in cands:
            if all(np.min(np.linalg.norm(c[4][:, None] - o[4][None], axis=-1)) > CLEARANCE for o in chosen):
                chosen.append(c)
            if len(chosen) == count:
                break
        for i, (score, x, y, h, P, mean, dlr) in enumerate(chosen):
            rows.append(dict(run_id=f"b{shape[0]}{i + 1}", shape=shape, x=f"{x:.3f}", y=f"{y:.3f}",
                             heading_deg=f"{np.degrees(h):.1f}", size=size, v=v, duration=dur,
                             score=f"{score:.3f}", loose=f"{np.mean(mean < 0.33):.2f}",
                             packed=f"{np.mean(mean > 0.67):.2f}", lr_differ=f"{np.mean(dlr > 0.3):.2f}",
                             example=int(i == 0)))
        print(f"{shape:9s} {len(chosen)}/{count} placements (from {len(cands)} valid candidates), "
              f"scores {[round(c[0], 2) for c in chosen]}")
    with open(PLAN, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    print(f"wrote {PLAN}")


if __name__ == "__main__":
    main()
