#!/usr/bin/env python3
"""
Figures: f_known vs KNODE on fixed shapes (exp7 logs: straight, circle, figure-eight)
driven over a varied patch of the validation map.

Two kinds of prediction, both from the logged commands:

  dead reckoning   one open-loop rollout over the whole ~30 s, from the true
                   state 3 s in.  KNODE's context is updated online from the
                   MEASURED wheel torques and wheel speeds, but its slip
                   features use the PREDICTED body velocity (the true one is not
                   observable without external sensing), so nothing feeds back
                   the true trajectory.
  2 s predictions  every 2 s, reset to the true state and predict 2 s ahead
                   with the context from the preceding 0.5 s held fixed, i.e.
                   exactly the protocol the model was trained and scored on.

Usage:  ~/knode-venv/bin/python -m knode.shape_figures [--model proprio_seed0]
Writes data_collection/plots/knode/shapes_<shape>.png and shapes_overview.png.
"""

import argparse
import glob
import os

import numpy as np
import torch

from knode import data
from knode.compare import PLOT_DIR, load_model
from knode.known_model import KnownParams
from knode.train import MODELS_DIR

SHAPES = ["straight", "circle", "figure8"]
TITLES = {"straight": "Straight line", "circle": "Circle", "figure8": "Figure-eight"}
C_TRUE, C_FK, C_KN = "#1f1f1f", "#f47230", "#257de0"   # ink, series slot 2, series slot 1
T_START = 3.0      # s, skip settling
SEG = 2.0          # s, receding prediction length


def f_known_t(s, u, p):
    return torch.stack([(p.k_v * u[:, 0] - s[:, 0]) / p.tau_v, -s[:, 1] / p.tau_v,
                        (p.k_w * u[:, 1] - s[:, 2]) / p.tau_w], dim=1)


def pose_dot(p, s):
    c, sn = torch.cos(p[:, 2]), torch.sin(p[:, 2])
    return torch.stack([s[:, 0] * c - s[:, 1] * sn, s[:, 0] * sn + s[:, 1] * c, s[:, 2]], dim=1)


def rk4_step(model, prm, s, p, u, c, dt):
    def d(s_):
        out = f_known_t(s_, u, prm)
        return out if model is None else out + model(s_, u, c)
    k1 = d(s);                q1 = pose_dot(p, s)
    s2 = s + .5 * dt * k1;    p2 = p + .5 * dt * q1;   k2 = d(s2); q2 = pose_dot(p2, s2)
    s3 = s + .5 * dt * k2;    p3 = p + .5 * dt * q2;   k3 = d(s3); q3 = pose_dot(p3, s3)
    s4 = s + dt * k3;         p4 = p + dt * q3;        k4 = d(s4); q4 = pose_dot(p4, s4)
    return s + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4), p + dt / 6 * (q1 + 2 * q2 + 2 * q3 + q4)


def slip(run, k, s):
    """Left/right slip at row k for body twist s = [v_fwd, v_lat, omega]."""
    c = run.cols
    rim_l = data.WHEEL_RADIUS * (c["w0_ang_vel"][k] + c["w2_ang_vel"][k]) / 2
    rim_r = data.WHEEL_RADIUS * (c["w1_ang_vel"][k] + c["w3_ang_vel"][k]) / 2
    return (rim_l - (s[0] - s[2] * data.TRACK_WIDTH / 2),
            rim_r - (s[0] + s[2] * data.TRACK_WIDTH / 2))


@torch.no_grad()
def dead_reckon(run, model, spec, prm, k0):
    feats, dt = spec["context_features"], run.dt
    n_ctx = max(1, int(round(spec["context_s"] / dt)))
    F = np.stack([run.cols[f] for f in feats], axis=1).astype(float) if feats else None
    i_sl, i_sr = (feats.index("slip_left"), feats.index("slip_right")) if model else (None, None)
    N = len(run.t)
    S, P = np.zeros((N, 3)), np.zeros((N, 3))
    S[k0], P[k0] = run.s[k0], run.pose[k0]
    s = torch.tensor(run.s[k0:k0 + 1], dtype=torch.float32)
    p = torch.tensor(run.pose[k0:k0 + 1], dtype=torch.float32)
    for k in range(k0, N - 1):
        c = torch.zeros((1, 0))
        if model is not None:
            F[k, i_sl], F[k, i_sr] = slip(run, k, S[k])    # slip from the PREDICTED twist
            c = torch.tensor(F[k - n_ctx + 1:k + 1].mean(0, keepdims=True), dtype=torch.float32)
        u = torch.tensor(run.u[k:k + 1], dtype=torch.float32)
        s, p = rk4_step(model, prm, s, p, u, c, dt)
        S[k + 1], P[k + 1] = s.numpy()[0], p.numpy()[0]
    return S, P


@torch.no_grad()
def segments(run, model, spec, prm, k0):
    """Receding 2 s predictions; returns list of (k_start, pose array (L,3))."""
    feats, dt = spec["context_features"], run.dt
    n_ctx = max(1, int(round(spec["context_s"] / dt)))
    L = int(round(SEG / dt))
    F = np.stack([run.cols[f] for f in feats], axis=1) if (model is not None and feats) else None
    out = []
    for ks in range(k0, len(run.t) - L, L):
        s = torch.tensor(run.s[ks:ks + 1], dtype=torch.float32)
        p = torch.tensor(run.pose[ks:ks + 1], dtype=torch.float32)
        c = (torch.tensor(F[ks - n_ctx + 1:ks + 1].mean(0, keepdims=True), dtype=torch.float32)
             if F is not None else torch.zeros((1, 0)))
        poses = [p.numpy()[0]]
        for k in range(ks, ks + L):
            s, p = rk4_step(model, prm, s, p, torch.tensor(run.u[k:k + 1], dtype=torch.float32), c, dt)
            poses.append(p.numpy()[0])
        out.append((ks, np.array(poses)))
    return out


def load_map(name):
    d = np.loadtxt(os.path.join(data.PKG_DIR, "maps", name + ".csv"), delimiter=",")
    xs, ys = np.unique(d[:, 0]), np.unique(d[:, 1])
    kphi = data.remap_kphi(d[:, 2]).reshape(len(ys), len(xs))
    return xs, ys, kphi


def style_axes(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#9c9c9c")
    ax.tick_params(colors="#5c5c5c", labelsize=8)
    ax.grid(color="#e6e6e6", lw=0.6)
    ax.set_axisbelow(True)


def draw_map(ax, xs, ys, kphi, box, norm):
    im = ax.imshow(kphi, origin="lower", cmap="Greys", norm=norm, alpha=0.55,
                   extent=[xs[0], xs[-1], ys[0], ys[-1]], interpolation="nearest")
    ax.set_xlim(box[0], box[1]); ax.set_ylim(box[2], box[3])
    ax.set_aspect("equal")
    ax.set_xlabel("x (m)", fontsize=9, color="#5c5c5c"); ax.set_ylabel("y (m)", fontsize=9, color="#5c5c5c")
    ax.tick_params(colors="#5c5c5c", labelsize=8)
    return im


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="proprio_seed0", help="folder in knode/models")
    args = ap.parse_args()

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm
    from matplotlib.lines import Line2D

    spec, model = load_model(os.path.join(MODELS_DIR, args.model))
    prm = KnownParams(**spec["f_known"])
    os.makedirs(PLOT_DIR, exist_ok=True)
    norm = LogNorm(data.MAP_REMAP["soft"], data.MAP_REMAP["packed"])
    legend_lines = [Line2D([], [], color=C_TRUE, lw=2, label="simulated (truth)"),
                    Line2D([], [], color=C_FK, lw=2, ls="--", label="f_known"),
                    Line2D([], [], color=C_KN, lw=2, label=f"KNODE ({args.model.split('_seed')[0]})")]

    results = {}
    for shape in SHAPES:
        paths = sorted(glob.glob(os.path.join(data.LOGS_DIR, f"exp7_{shape}_*.csv")))
        if not paths:
            print(f"no exp7 log for {shape}; skipping")
            continue
        run = data.load_run(paths[-1])
        k0 = int(np.searchsorted(run.t, T_START))
        Sf, Pf = dead_reckon(run, None, spec, prm, k0)
        Sk, Pk = dead_reckon(run, model, spec, prm, k0)
        seg_f = segments(run, None, spec, prm, k0)
        seg_k = segments(run, model, spec, prm, k0)
        results[shape] = dict(run=run, k0=k0, Sf=Sf, Pf=Pf, Sk=Sk, Pk=Pk, seg_f=seg_f, seg_k=seg_k,
                              map=str(run.cols["map"][0]))

    if not results:
        raise SystemExit("no exp7 logs found: run bin/exp7_shape_paths first")

    xs, ys, kphi = load_map(next(iter(results.values()))["map"])
    print(f"model: {args.model}   f_known: {prm}")
    print(f"{'shape':10s} {'driven':>7s} {'DR end err f_known':>19s} {'KNODE':>7s} "
          f"{'2 s err f_known':>16s} {'KNODE':>7s}")

    boxes = {}
    for shape, r in results.items():
        run, k0 = r["run"], r["k0"]
        t = run.t[k0:] - run.t[k0]
        true_xy = run.pose[k0:, :2]
        e_f = np.linalg.norm(r["Pf"][k0:, :2] - true_xy, axis=1)
        e_k = np.linalg.norm(r["Pk"][k0:, :2] - true_xy, axis=1)
        L = int(round(SEG / run.dt))
        se_f = np.array([np.linalg.norm(P[-1, :2] - run.pose[ks + L, :2]) for ks, P in r["seg_f"]])
        se_k = np.array([np.linalg.norm(P[-1, :2] - run.pose[ks + L, :2]) for ks, P in r["seg_k"]])
        r.update(t=t, e_f=e_f, e_k=e_k, se_f=se_f, se_k=se_k)
        driven = np.sum(np.linalg.norm(np.diff(true_xy, axis=0), axis=1))
        print(f"{shape:10s} {driven:6.1f}m {e_f[-1] * 100:17.1f}cm {e_k[-1] * 100:5.1f}cm "
              f"{se_f.mean() * 100:14.1f}cm {se_k.mean() * 100:5.1f}cm")

        allxy = np.vstack([true_xy, r["Pf"][k0:, :2], r["Pk"][k0:, :2]])
        lo, hi = allxy.min(0) - 0.6, allxy.max(0) + 0.6
        lo = np.maximum(lo, [xs[0], ys[0]]); hi = np.minimum(hi, [xs[-1], ys[-1]])
        boxes[shape] = (lo[0], hi[0], lo[1], hi[1])

        # ------------------------------------------------------------ per-shape figure
        fig = plt.figure(figsize=(16, 11.5), facecolor="white")
        gs = fig.add_gridspec(3, 3, height_ratios=[1, 1, 0.8], hspace=0.42, wspace=0.28)
        ax_dr = fig.add_subplot(gs[0:2, 0]); ax_sg = fig.add_subplot(gs[0:2, 1])
        ax_soil = fig.add_subplot(gs[0, 2]); ax_err = fig.add_subplot(gs[1, 2])
        ax_v = fig.add_subplot(gs[2, 0]); ax_w = fig.add_subplot(gs[2, 1]); ax_se = fig.add_subplot(gs[2, 2])

        im = draw_map(ax_dr, xs, ys, kphi, boxes[shape], norm)
        ax_dr.plot(*true_xy.T, color=C_TRUE, lw=2.2)
        ax_dr.plot(*r["Pf"][k0:, :2].T, color=C_FK, lw=2, ls="--")
        ax_dr.plot(*r["Pk"][k0:, :2].T, color=C_KN, lw=2)
        tick = np.arange(0, len(t), int(round(10 / run.dt)))     # dots every 10 s
        for P, col in ((true_xy, C_TRUE), (r["Pf"][k0:, :2], C_FK), (r["Pk"][k0:, :2], C_KN)):
            ax_dr.scatter(*P[tick].T, s=36, color=col, edgecolor="white", linewidth=1.5, zorder=5)
        ax_dr.scatter(*true_xy[0], s=90, marker="o", facecolor="white", edgecolor=C_TRUE, lw=2, zorder=6)
        ax_dr.set_title(f"Dead reckoning over {t[-1]:.0f} s (open circle = start, dots every 10 s)", fontsize=10, loc="left")
        cb = fig.colorbar(im, ax=[ax_dr, ax_sg], orientation="horizontal", fraction=0.035,
                          pad=0.07, aspect=50)
        cb.set_label("soil Kphi, Pa/m (white = loose, grey = packed)", fontsize=8, color="#5c5c5c")
        cb.ax.tick_params(labelsize=7, colors="#5c5c5c"); cb.outline.set_visible(False)

        draw_map(ax_sg, xs, ys, kphi, boxes[shape], norm)
        ax_sg.plot(*true_xy.T, color=C_TRUE, lw=2.2)
        for (ks, P) in r["seg_f"]:
            ax_sg.plot(*P[:, :2].T, color=C_FK, lw=1.8, ls="--")
        for (ks, P) in r["seg_k"]:
            ax_sg.plot(*P[:, :2].T, color=C_KN, lw=1.8)
            ax_sg.scatter(*P[0, :2], s=18, color=C_TRUE, zorder=5)
        ax_sg.set_title("2 s predictions, restarted from the true state every 2 s",
                        fontsize=10, loc="left")

        lv = np.stack([run.cols[f"level_w{i}"] for i in range(4)], 1)[k0:]
        left, right = (lv[:, 0] + lv[:, 2]) / 2, (lv[:, 1] + lv[:, 3]) / 2
        ax_soil.fill_between(t, left, right, color="#d9d9d9", lw=0)
        ax_soil.plot(t, left, color="#5c5c5c", lw=1.5)
        ax_soil.plot(t, right, color="#5c5c5c", lw=1.5, ls=":")
        ax_soil.set_ylim(-0.05, 1.05); ax_soil.set_yticks([0, 0.5, 1])
        ax_soil.set_yticklabels(["loose", "", "packed"])
        ax_soil.text(t[-1], left[-1], " left", fontsize=8, color="#5c5c5c", va="center")
        ax_soil.text(t[-1], right[-1], " right", fontsize=8, color="#5c5c5c", va="center")
        ax_soil.set_title("Soil under the left / right wheels (shaded = difference)", fontsize=10, loc="left")

        ax_err.plot(t, e_f * 100, color=C_FK, lw=2, ls="--")
        ax_err.plot(t, e_k * 100, color=C_KN, lw=2)
        ax_err.text(t[-1], e_f[-1] * 100, f" {e_f[-1] * 100:.0f} cm", fontsize=8, color="#1f1f1f", va="center")
        ax_err.text(t[-1], e_k[-1] * 100, f" {e_k[-1] * 100:.0f} cm", fontsize=8, color="#1f1f1f", va="center")
        ax_err.set_ylabel("cm", fontsize=9, color="#5c5c5c")
        ax_err.set_title("Dead-reckoning position error", fontsize=10, loc="left")

        ax_v.plot(t, run.s[k0:, 0], color=C_TRUE, lw=1.4)
        ax_v.plot(t, r["Sf"][k0:, 0], color=C_FK, lw=2, ls="--")
        ax_v.plot(t, r["Sk"][k0:, 0], color=C_KN, lw=2)
        ax_v.set_ylabel("m/s", fontsize=9, color="#5c5c5c")
        ax_v.set_title("Forward speed (dead reckoning)", fontsize=10, loc="left")
        ax_w.plot(t, run.s[k0:, 2], color=C_TRUE, lw=1.4)
        ax_w.plot(t, r["Sf"][k0:, 2], color=C_FK, lw=2, ls="--")
        ax_w.plot(t, r["Sk"][k0:, 2], color=C_KN, lw=2)
        ax_w.set_ylabel("rad/s", fontsize=9, color="#5c5c5c")
        ax_w.set_title("Yaw rate (dead reckoning)", fontsize=10, loc="left")

        seg_t = np.array([run.t[ks] - run.t[k0] for ks, _ in r["seg_f"]])
        w = 0.7
        ax_se.bar(seg_t + 1 - w / 2 - 0.02, se_f * 100, w, color=C_FK, edgecolor="white", linewidth=2)
        ax_se.bar(seg_t + 1 + w / 2 + 0.02, se_k * 100, w, color=C_KN, edgecolor="white", linewidth=2)
        ax_se.set_ylabel("cm", fontsize=9, color="#5c5c5c")
        ax_se.set_title(f"2 s prediction error (mean: f_known {se_f.mean() * 100:.1f} cm, "
                        f"KNODE {se_k.mean() * 100:.1f} cm)", fontsize=10, loc="left")

        for a in (ax_soil, ax_err, ax_v, ax_w, ax_se):
            style_axes(a); a.set_xlabel("time (s)", fontsize=9, color="#5c5c5c")
            a.set_xlim(0, t[-1] + (2.5 if a in (ax_soil, ax_err) else 0.5))
        fig.legend(handles=legend_lines, loc="upper right", ncol=3, frameon=False, fontsize=10,
                   bbox_to_anchor=(0.98, 0.985))
        fig.suptitle(f"{TITLES[shape]} on the validation map — f_known vs KNODE ({args.model})",
                     x=0.02, ha="left", y=0.985, fontsize=13, fontweight="bold")
        out = os.path.join(PLOT_DIR, f"shapes_{shape}.png")
        fig.savefig(out, dpi=130, bbox_inches="tight"); plt.close(fig)
        print(f"   wrote {out}")

    # ---------------------------------------------------------------- overview
    ov_boxes = {}
    for sh, b in boxes.items():          # overview: at least 0.75 wide per unit height, for the titles
        w_min = 0.75 * (b[3] - b[2])
        pad = max(0.0, (w_min - (b[1] - b[0])) / 2)
        ov_boxes[sh] = (b[0] - pad, b[1] + pad, b[2], b[3])
    widths = [(b[1] - b[0]) / (b[3] - b[2]) for b in (ov_boxes[s] for s in results)]
    fig, axs = plt.subplots(1, len(results), figsize=(6.2 * sum(widths) + 2, 6.6), facecolor="white",
                            gridspec_kw={"width_ratios": widths, "wspace": 0.18})
    axs = np.atleast_1d(axs)
    for ax, (shape, r) in zip(axs, results.items()):
        k0 = r["k0"]
        im = draw_map(ax, xs, ys, kphi, ov_boxes[shape], norm)
        ax.plot(*r["run"].pose[k0:, :2].T, color=C_TRUE, lw=2.2)
        ax.plot(*r["Pf"][k0:, :2].T, color=C_FK, lw=2, ls="--")
        ax.plot(*r["Pk"][k0:, :2].T, color=C_KN, lw=2)
        ax.scatter(*r["run"].pose[k0, :2], s=80, facecolor="white", edgecolor=C_TRUE, lw=2, zorder=6)
        ax.set_title(f"{TITLES[shape]}: error after {r['t'][-1]:.0f} s\n"
                     f"f_known {r['e_f'][-1] * 100:.0f} cm   ·   KNODE {r['e_k'][-1] * 100:.0f} cm",
                     fontsize=11, loc="left")
    cb = fig.colorbar(im, ax=list(axs), fraction=0.015, pad=0.02)
    cb.set_label("soil Kphi, Pa/m (white = loose, grey = packed)", fontsize=9, color="#5c5c5c")
    cb.outline.set_visible(False)
    fig.legend(handles=legend_lines, loc="lower center", ncol=3, frameon=False, fontsize=10,
               bbox_to_anchor=(0.45, -0.01))
    fig.suptitle("Dead reckoning from commands over ~30 s on the validation map (start = open circle)",
                 x=0.02, ha="left", fontsize=13, fontweight="bold")
    out = os.path.join(PLOT_DIR, "shapes_overview.png")
    fig.savefig(out, dpi=130, bbox_inches="tight"); plt.close(fig)
    print(f"   wrote {out}")


if __name__ == "__main__":
    main()
