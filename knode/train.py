#!/usr/bin/env python3
"""
Train the KNODE residual model:   s_dot = f_known(s, u) + f_NN(s, u, c)

  s = [v_fwd, v_lat, yaw_rate]   body twist
  u = [cmd_v, cmd_omega]         command
  c = context vector             mean of some logged signals over the last
                                 --ctx seconds BEFORE the prediction starts,
                                 held constant over the prediction (see below)

Context feature sets (--features):
  none             commands only: f_NN fixes f_known's structural error
  proprio          wheel torques, wheel speeds, left/right slip (data.FEATURE_SETS)
  terrain          true firmness level under each wheel (privileged, upper bound)
  proprio+terrain  both

Training uses multiple shooting: each run is cut into --window second windows
(stride --stride).  Every window starts from the measured twist, the model is
rolled out open loop with RK4 at the log interval (inputs held between
samples, as in known_model.rollout and the planned C++ deployment), and the
loss is the twist error over the window, each channel scaled by its training
std.  Early stopping is on the validation MAP (different terrain field).

Why the context is held at its value before the window, not fed in along it:
slip and wheel speed at time k encode the TRUE velocity at time k, so feeding
measured features along the window lets the network copy the answer.  Holding
c fixed from the past means the model must infer the terrain from recent
proprioception and predict forward, which is what an estimator or an MPC
horizon can actually use.  The true terrain is held the same way, so the
comparison is fair.

Outputs, in knode/models/<name>/:
  model.json     weights + normalisation + f_known params (for the C++ port)
  model.pt       torch state dict
  metrics.json   position / twist errors vs horizon, f_known vs KNODE
  training.png   loss curves and example validation rollouts
and one line appended to knode/models/summary.csv.

Usage (inside the venv):
  ~/knode-venv/bin/python -m knode.train --features proprio
"""

import argparse
import csv
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn

from knode import data
from knode.known_model import load_params

CONTEXT_SETS = {
    "none": [],
    "proprio": data.FEATURE_SETS["proprio"],
    "terrain": [f"level_w{i}" for i in range(4)],
    "proprio+terrain": data.FEATURE_SETS["proprio"] + [f"level_w{i}" for i in range(4)],
}
STATE_NAMES = ["v_fwd", "v_lat", "yaw_rate"]
INPUT_NAMES = ["cmd_v", "cmd_omega"]
EVAL_HORIZONS = [0.5, 1.0, 2.0]   # s
MODELS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")


# -----------------------------------------------------------------------------
# Data
# -----------------------------------------------------------------------------

def build_windows(runs, feats, window_s, stride_s, ctx_s):
    """Stack windows from all runs -> dict of float32 arrays."""
    S, U, P, C, names = [], [], [], [], []
    dt = None
    for r in runs:
        if dt is None:
            dt = r.dt
        elif abs(r.dt - dt) > 1e-6:
            raise SystemExit(f"{r.name}: log interval {r.dt} differs from {dt}")
        w = data.windows(r, window_s, stride_s, skip_start_s=max(3.0, ctx_s))
        if w is None:
            continue
        k0 = np.searchsorted(r.t, w["t0"])
        if feats:
            missing = [c for c in feats if c not in r.cols]
            if missing:
                raise SystemExit(f"{r.name}: missing columns {missing}")
            F = np.stack([r.cols[c] for c in feats], axis=1)
            n = max(1, int(round(ctx_s / dt)))
            cs = np.vstack([np.zeros((1, F.shape[1])), np.cumsum(F, axis=0)])
            ctx = (cs[k0 + 1] - cs[k0 + 1 - n]) / n      # mean over rows k0-n+1 .. k0
        else:
            ctx = np.zeros((len(k0), 0))
        S.append(w["s"]); U.append(w["u"]); P.append(w["pose"]); C.append(ctx)
        names += [r.name] * len(k0)
    out = {k: np.concatenate(v).astype(np.float32) for k, v in
           (("s", S), ("u", U), ("pose", P), ("c", C))}
    out["run"] = np.array(names)
    out["dt"] = dt
    return out


# -----------------------------------------------------------------------------
# Model
# -----------------------------------------------------------------------------

class Residual(nn.Module):
    """f_NN(s, u, c) = out_scale * MLP((x - mean) / std),  x = [s, u, c]."""

    def __init__(self, in_mean, in_std, out_scale, hidden=64, layers=2):
        super().__init__()
        n_in = len(in_mean)
        mods, d = [], n_in
        for _ in range(layers):
            mods += [nn.Linear(d, hidden), nn.Tanh()]
            d = hidden
        last = nn.Linear(d, 3)
        nn.init.zeros_(last.weight); nn.init.zeros_(last.bias)   # start exactly at f_known
        self.mlp = nn.Sequential(*mods, last)
        self.register_buffer("in_mean", torch.tensor(in_mean, dtype=torch.float32))
        self.register_buffer("in_std", torch.tensor(in_std, dtype=torch.float32))
        self.register_buffer("out_scale", torch.tensor(out_scale, dtype=torch.float32))

    def forward(self, s, u, c):
        x = (torch.cat([s, u, c], dim=-1) - self.in_mean) / self.in_std
        return self.mlp(x) * self.out_scale


def f_known_t(s, u, prm):
    return torch.stack([(prm.k_v * u[:, 0] - s[:, 0]) / prm.tau_v,
                        -s[:, 1] / prm.tau_v,
                        (prm.k_w * u[:, 1] - s[:, 2]) / prm.tau_w], dim=1)


def pose_dot_t(p, s):
    c, sn = torch.cos(p[:, 2]), torch.sin(p[:, 2])
    return torch.stack([s[:, 0] * c - s[:, 1] * sn, s[:, 0] * sn + s[:, 1] * c, s[:, 2]], dim=1)


def rollout_t(model, prm, s0, p0, U, C, dt, steps=None):
    """RK4 open-loop rollout; model=None gives f_known alone. Returns S, P (W, L, 3)."""
    L = U.shape[1] if steps is None else steps + 1

    def deriv(s, u):
        d = f_known_t(s, u, prm)
        return d if model is None else d + model(s, u, C)

    s, p = s0, p0
    S, P = [s], [p]
    for k in range(L - 1):
        u = U[:, k]
        k1 = deriv(s, u);              q1 = pose_dot_t(p, s)
        s2 = s + 0.5 * dt * k1;        p2 = p + 0.5 * dt * q1
        k2 = deriv(s2, u);             q2 = pose_dot_t(p2, s2)
        s3 = s + 0.5 * dt * k2;        p3 = p + 0.5 * dt * q2
        k3 = deriv(s3, u);             q3 = pose_dot_t(p3, s3)
        s4 = s + dt * k3;              p4 = p + dt * q3
        k4 = deriv(s4, u);             q4 = pose_dot_t(p4, s4)
        s = s + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        p = p + dt / 6 * (q1 + 2 * q2 + 2 * q3 + q4)
        S.append(s); P.append(p)
    return torch.stack(S, 1), torch.stack(P, 1)


# -----------------------------------------------------------------------------
# Evaluation
# -----------------------------------------------------------------------------

@torch.no_grad()
def predict(model, prm, W, dt, chunk=2048):
    S, P = [], []
    for i in range(0, len(W["s"]), chunk):
        sl = slice(i, i + chunk)
        s, p = rollout_t(model, prm, torch.from_numpy(W["s"][sl, 0]),
                         torch.from_numpy(W["pose"][sl, 0]),
                         torch.from_numpy(W["u"][sl]), torch.from_numpy(W["c"][sl]), dt)
        S.append(s.numpy()); P.append(p.numpy())
    return np.concatenate(S), np.concatenate(P)


def metrics(W, S, P, dt):
    out = {}
    for h in EVAL_HORIZONS:
        k = int(round(h / dt))
        if k >= W["s"].shape[1]:
            continue
        pos = np.linalg.norm(P[:, k, :2] - W["pose"][:, k, :2], axis=1)
        tw = np.sqrt(np.mean((S[:, 1:k + 1] - W["s"][:, 1:k + 1]) ** 2, axis=(0, 1)))
        out[f"{h:g}s"] = {"pos_median_m": float(np.median(pos)),
                          "pos_p90_m": float(np.percentile(pos, 90)),
                          "rmse_v_fwd": float(tw[0]), "rmse_v_lat": float(tw[1]),
                          "rmse_yaw": float(tw[2])}
    return out


def print_metrics(title, m_known, m_model):
    print(f"\n{title}")
    print(f"  {'horizon':>7s} {'':>8s} {'pos med':>8s} {'pos p90':>8s} "
          f"{'v_fwd':>7s} {'v_lat':>7s} {'yaw':>7s}   (twist RMSE over the horizon)")
    for h in m_known:
        for lab, m in (("f_known", m_known[h]), ("KNODE", m_model[h])):
            print(f"  {h:>7s} {lab:>8s} {m['pos_median_m'] * 100:6.2f}cm {m['pos_p90_m'] * 100:6.2f}cm "
                  f"{m['rmse_v_fwd']:7.4f} {m['rmse_v_lat']:7.4f} {m['rmse_yaw']:7.4f}")


# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--features", choices=list(CONTEXT_SETS), default="proprio")
    ap.add_argument("--name", default=None, help="output folder (default <features>_seed<seed>)")
    ap.add_argument("--params", default="knode/f_known.json")
    ap.add_argument("--train-map", default=data.TRAIN_MAP)
    ap.add_argument("--val-map", default=data.VAL_MAP)
    ap.add_argument("--window", type=float, default=2.0, help="shooting window (s)")
    ap.add_argument("--stride", type=float, default=0.25, help="window stride for training (s)")
    ap.add_argument("--ctx", type=float, default=0.5, help="context averaging period (s)")
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--patience", type=int, default=40, help="early-stopping patience (epochs)")
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--wd", type=float, default=1e-4, help="weight decay")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()
    sys.stdout.reconfigure(line_buffering=True)   # progress shows up in redirected logs

    torch.manual_seed(args.seed); np.random.seed(args.seed)
    torch.set_num_threads(args.threads)
    name = args.name or f"{args.features.replace('+', '_')}_seed{args.seed}"
    out_dir = os.path.join(MODELS_DIR, name)
    os.makedirs(out_dir, exist_ok=True)

    # ---- data ---------------------------------------------------------------
    data.SPLIT_PATTERNS["train"] = [f"exp6_{args.train_map}_seed*.csv"]
    data.SPLIT_PATTERNS["val"] = [f"exp6_{args.val_map}_seed*.csv"]
    train_runs, val_runs = data.load_split("train"), data.load_split("val")
    if not train_runs or not val_runs:
        raise SystemExit("need train and val runs (scripts/run_sweep.py)")
    prm = load_params(args.params)
    feats = CONTEXT_SETS[args.features]
    Wt = build_windows(train_runs, feats, args.window, args.stride, args.ctx)
    Wv = build_windows(val_runs, feats, args.window, 0.5, args.ctx)
    Wte = build_windows(train_runs, feats, args.window, 0.5, args.ctx)   # train, for eval only
    dt = Wt["dt"]
    print(f"f_known: {prm}")
    print(f"features '{args.features}' ({len(feats)}): {feats}")
    print(f"windows: train {len(Wt['s'])}, val {len(Wv['s'])}  ({args.window} s, dt {dt} s)")

    # ---- normalisation (train only) ------------------------------------------
    x = np.concatenate([Wt["s"][:, 0], Wt["u"][:, 0], Wt["c"]], axis=1)
    in_mean, in_std = x.mean(0), np.maximum(x.std(0), 1e-6)
    s_all, u_all = Wt["s"].reshape(-1, 3), Wt["u"].reshape(-1, 2)
    steady = np.c_[prm.k_v * u_all[:, 0], np.zeros(len(u_all)), prm.k_w * u_all[:, 1]]
    out_scale = (s_all - steady).std(0) / np.array([prm.tau_v, prm.tau_v, prm.tau_w])
    s_std = torch.tensor(s_all.std(0), dtype=torch.float32)

    model = Residual(in_mean, in_std, out_scale, args.hidden, args.layers)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=args.patience // 3)

    T = {k: torch.from_numpy(Wt[k]) for k in ("s", "u", "pose", "c")}
    V = {k: torch.from_numpy(Wv[k]) for k in ("s", "u", "pose", "c")}

    def loss_fn(B, idx=None):
        g = (lambda a: a) if idx is None else (lambda a: a[idx])
        S, _ = rollout_t(model, prm, g(B["s"])[:, 0], g(B["pose"])[:, 0], g(B["u"]), g(B["c"]), dt)
        return (((S[:, 1:] - g(B["s"])[:, 1:]) / s_std) ** 2).mean()

    with torch.no_grad():
        base_val = loss_fn(V).item()
    print(f"val loss of f_known alone: {base_val:.4f}\n")

    # ---- train ----------------------------------------------------------------
    hist, best, best_state, bad = [], float("inf"), None, 0
    n = len(Wt["s"]); t_start = time.time()
    for ep in range(args.epochs):
        model.train()
        perm = torch.randperm(n); tot = 0.0
        for i in range(0, n, args.batch):
            idx = perm[i:i + args.batch]
            loss = loss_fn(T, idx)
            opt.zero_grad(); loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); tot += loss.item() * len(idx)
        model.eval()
        with torch.no_grad():
            vl = loss_fn(V).item()
        sched.step(vl)
        hist.append((tot / n, vl))
        if vl < best - 1e-5:
            best, bad = vl, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
        if ep % 5 == 0 or bad == 0:
            print(f"epoch {ep:3d}  train {tot / n:.4f}  val {vl:.4f}  best {best:.4f}  "
                  f"lr {opt.param_groups[0]['lr']:.1e}  {time.time() - t_start:5.0f}s")
        if bad >= args.patience:
            print(f"early stop at epoch {ep} (no val improvement for {args.patience} epochs)")
            break
    model.load_state_dict(best_state)
    model.eval()

    # ---- evaluate -----------------------------------------------------------
    res = {}
    for split, W in (("train", Wte), ("val", Wv)):
        Sk, Pk = predict(None, prm, W, dt)
        Sm, Pm = predict(model, prm, W, dt)
        res[split] = {"f_known": metrics(W, Sk, Pk, dt), "knode": metrics(W, Sm, Pm, dt)}
        print_metrics(f"{split} ({len(W['s'])} windows)", res[split]["f_known"], res[split]["knode"])
        if split == "val":
            val_pred = (Sk, Sm)

    # ---- export ---------------------------------------------------------------
    layers = [{"W": m.weight.detach().numpy().tolist(), "b": m.bias.detach().numpy().tolist()}
              for m in model.mlp if isinstance(m, nn.Linear)]
    spec = {
        "name": name,
        "equation": "s_dot = f_known(s,u) + out_scale * MLP((x - input_mean) / input_std)",
        "mlp": "hidden layers: h = tanh(W h + b); last layer linear",
        "state": STATE_NAMES, "inputs": INPUT_NAMES,
        "input_order": STATE_NAMES + INPUT_NAMES + feats,
        "context_features": feats, "context_s": args.ctx,
        "context_rule": "mean of each feature over the last context_s seconds, held over the prediction",
        "dt": dt, "integrator": "RK4, inputs held between samples",
        "f_known": prm.to_dict(),
        "input_mean": in_mean.tolist(), "input_std": in_std.tolist(),
        "out_scale": out_scale.tolist(), "layers": layers,
        "train_map": args.train_map, "val_map": args.val_map,
        "args": vars(args),
    }
    with open(os.path.join(out_dir, "model.json"), "w") as f:
        json.dump(spec, f)
    torch.save(model.state_dict(), os.path.join(out_dir, "model.pt"))
    with open(os.path.join(out_dir, "metrics.json"), "w") as f:
        json.dump({"history": hist, "best_val_loss": best, "f_known_val_loss": base_val,
                   "metrics": res}, f, indent=2)

    summary = os.path.join(MODELS_DIR, "summary.csv")
    new = not os.path.exists(summary)
    with open(summary, "a", newline="") as f:
        wr = csv.writer(f)
        if new:
            wr.writerow(["name", "features", "seed", "epochs", "val_loss_f_known", "val_loss_knode",
                         "val_pos_1s_f_known_cm", "val_pos_1s_knode_cm",
                         "val_pos_2s_f_known_cm", "val_pos_2s_knode_cm",
                         "val_yaw_rmse_2s_f_known", "val_yaw_rmse_2s_knode"])
        vk, vm = res["val"]["f_known"], res["val"]["knode"]
        wr.writerow([name, args.features, args.seed, len(hist), f"{base_val:.4f}", f"{best:.4f}",
                     f"{vk['1s']['pos_median_m'] * 100:.2f}", f"{vm['1s']['pos_median_m'] * 100:.2f}",
                     f"{vk['2s']['pos_median_m'] * 100:.2f}", f"{vm['2s']['pos_median_m'] * 100:.2f}",
                     f"{vk['2s']['rmse_yaw']:.4f}", f"{vm['2s']['rmse_yaw']:.4f}"])

    # ---- plot -----------------------------------------------------------------
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(2, 3, figsize=(13, 6.5))
    h = np.array(hist)
    ax[0, 0].semilogy(h[:, 0], label="train"); ax[0, 0].semilogy(h[:, 1], label="val")
    ax[0, 0].axhline(base_val, color="k", ls="--", lw=0.8, label="f_known (val)")
    ax[0, 0].set_title("loss"); ax[0, 0].set_xlabel("epoch"); ax[0, 0].legend()
    hs = list(res["val"]["f_known"])
    xs = [float(k[:-1]) for k in hs]
    ax[0, 1].plot(xs, [res["val"]["f_known"][k]["pos_median_m"] * 100 for k in hs], "o-", label="f_known")
    ax[0, 1].plot(xs, [res["val"]["knode"][k]["pos_median_m"] * 100 for k in hs], "o-", label="KNODE")
    ax[0, 1].set_title("val: median position error"); ax[0, 1].set_xlabel("horizon (s)")
    ax[0, 1].set_ylabel("cm"); ax[0, 1].legend()
    ax[0, 2].axis("off")
    Sk, Sm = val_pred
    rng = np.random.default_rng(0)
    pick = rng.choice(len(Wv["s"]), 1)[0]
    tt = np.arange(Wv["s"].shape[1]) * dt
    for j, lab in enumerate(STATE_NAMES):
        a = ax[1, j]
        a.plot(tt, Wv["s"][pick, :, j], "k", label="measured")
        a.plot(tt, Sk[pick, :, j], "--", label="f_known")
        a.plot(tt, Sm[pick, :, j], label="KNODE")
        a.set_title(f"val window {pick} ({Wv['run'][pick][-12:]}): {lab}", fontsize=9)
        a.set_xlabel("s")
    ax[1, 0].legend(fontsize=8)
    fig.suptitle(f"{name}: features '{args.features}'")
    fig.tight_layout(); fig.savefig(os.path.join(out_dir, "training.png"), dpi=110)
    print(f"\nwrote {out_dir}/ (model.json, model.pt, metrics.json, training.png)")
    print(f"appended {summary}")


if __name__ == "__main__":
    main()
