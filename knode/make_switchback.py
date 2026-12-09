"""Random switchback reference path for exp10: snaking legs joined by hairpin turns.

Legs run alternately +x / -x and climb in y. Each leg snakes with a smooth bump
A sin(2 pi u) sin^2(pi u) (zero offset and slope at both ends, so it joins the
hairpins without a kink). Each hairpin is a semicircle of random radius; the hairpin
x positions are random too. Rejects draws whose curvature is tighter than R_MIN or
that come within MARGIN of the map edge.

Usage: ~/knode-venv/bin/python -m knode.make_switchback [--seed 42] [--legs N] [--wide]
Writes maps/paths/switchback[w]_s<seed>.csv (x,y; 2 cm spacing) and a preview .png.
"""
import argparse, os, numpy as np

HALF = 5.0          # patch map spans [-5, 5] in x and y
MARGIN = 0.8        # path must stay this far from the edge (exp10 aborts under 0.7)
R_MIN = 0.75        # m; tightest radius the rover can follow at 0.28 m/s (yaw-rate clamp, k_w 0.28)
SPACING = 0.02


def build(rng, legs, r_lo, r_hi, x_lo, x_hi):
    radii = rng.uniform(r_lo, r_hi, legs - 1)
    span = 2 * radii.sum()
    y = -0.5 * span + rng.uniform(-0.2, 0.2)          # centre the sweep in y
    right = rng.uniform(x_lo, x_hi, legs)              # hairpin x on the +x side
    left = -rng.uniform(x_lo, x_hi, legs)
    pts, x_now = [], left[0]
    for i in range(legs):
        go_right = i % 2 == 0
        x_end = right[i] if go_right else left[i]
        L = abs(x_end - x_now)
        A = rng.uniform(0.2, 0.35) * rng.choice([-1, 1])
        u = np.linspace(0, 1, int(np.ceil(L / SPACING)) + 1)
        xs = x_now + (x_end - x_now) * u
        ys = y + A * np.sin(2 * np.pi * u) * np.sin(np.pi * u) ** 2
        pts.append(np.c_[xs, ys][:-1])
        x_now = x_end
        if i == legs - 1:
            pts.append(np.c_[xs, ys][-1:])
            break
        r = radii[i]
        th = np.linspace(-np.pi / 2, np.pi / 2, int(np.ceil(np.pi * r / SPACING)) + 1)
        if go_right:
            arc = np.c_[x_now + r * np.cos(th), y + r + r * np.sin(th)]
        else:
            arc = np.c_[x_now - r * np.cos(th), y + r + r * np.sin(th)]
        pts.append(arc[:-1])
        y += 2 * r
    P = np.vstack(pts)
    # resample to uniform spacing
    s = np.r_[0, np.cumsum(np.hypot(*np.diff(P, axis=0).T))]
    ss = np.arange(0, s[-1], SPACING)
    return np.c_[np.interp(ss, s, P[:, 0]), np.interp(ss, s, P[:, 1])]


def min_radius(P):
    d1 = np.gradient(P, axis=0); d2 = np.gradient(d1, axis=0)
    k = np.abs(d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]) / np.maximum(np.hypot(*d1.T) ** 3, 1e-12)
    return 1 / k.max()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--legs", type=int, default=None)
    p.add_argument("--wide", action="store_true",
                   help="wider hairpins (R 1.1-1.4 m, 4 legs) -> switchbackw_s<seed>.csv")
    a = p.parse_args()
    if a.wide:
        legs, rr, xr, name, rmin = a.legs or 4, (1.1, 1.4), (1.8, 2.6), f"switchbackw_s{a.seed}", 1.05
    else:
        legs, rr, xr, name, rmin = a.legs or 5, (0.8, 1.05), (2.3, 3.0), f"switchback_s{a.seed}", R_MIN
    rng = np.random.default_rng(a.seed)
    for _ in range(1000):
        P = build(rng, legs, *rr, *xr)
        if np.abs(P).max() <= HALF - MARGIN and min_radius(P) >= rmin:
            break
    else:
        raise SystemExit("no valid path in 1000 draws")
    if a.wide:   # random 90-degree rotation + mirror so different seeds cover different soil
        k, flip = rng.integers(4), rng.random() < 0.5
        if flip: P = P * [-1, 1]
        c, s_ = np.cos(k * np.pi / 2), np.sin(k * np.pi / 2)
        P = np.round(P @ np.array([[c, s_], [-s_, c]]), 6)
    root = os.path.join(os.path.dirname(__file__), "..")
    out = os.path.join(root, "maps", "paths", f"{name}.csv")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    np.savetxt(out, P, delimiter=",", header="x,y", comments="", fmt="%.4f")
    L = np.hypot(*np.diff(P, axis=0).T).sum()
    h0 = np.degrees(np.arctan2(*(P[5] - P[0])[::-1]))
    print(f"{out}\nlength {L:.2f} m, min radius {min_radius(P):.2f} m, start ({P[0,0]:.3f}, {P[0,1]:.3f}) heading {h0:.1f} deg")
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.plot(*P.T); ax.plot(*P[0], "o"); ax.set_aspect("equal"); ax.set_xlim(-HALF, HALF); ax.set_ylim(-HALF, HALF)
    fig.savefig(out.replace(".csv", ".png"), dpi=90)


if __name__ == "__main__":
    main()
