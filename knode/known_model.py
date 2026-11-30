"""
Known (rigid-terrain) model f_known and its rollout.

    v_fwd_dot = (k_v * cmd_v     - v_fwd) / tau_v
    v_lat_dot =                  - v_lat  / tau_v     (no lateral actuation)
    omega_dot = (k_w * cmd_omega - omega) / tau_w

k_v, k_w are steady-state gains fitted on stiff terrain.  k_w in particular is
far below 1 for a 4-wheel skid-steer rover: turning drags the wheels sideways,
so the effective track width is much larger than the geometric one
(k_w ~= track / effective_track).  Folding that into f_known leaves KNODE to
learn only the terrain-dependent part of the residual.  Set k_v = k_w = 1 for
the textbook ideal diff-drive model.

Pose follows unicycle kinematics with lateral slip:
    x_dot     = v_fwd cos(th) - v_lat sin(th)
    y_dot     = v_fwd sin(th) + v_lat cos(th)
    th_dot    = omega

Inputs are piecewise constant between log samples (zero-order hold) and the
rollout uses fixed-step RK4 at the log interval, matching how the C++
deployment will step the model.
"""

import json

import numpy as np


class KnownParams:
    def __init__(self, tau_v, tau_w, k_v=1.0, k_w=1.0):
        self.tau_v, self.tau_w, self.k_v, self.k_w = tau_v, tau_w, k_v, k_w

    def __repr__(self):
        return (f"tau_v={self.tau_v:.3f}s k_v={self.k_v:.3f}  "
                f"tau_w={self.tau_w:.3f}s k_w={self.k_w:.3f}")

    def to_dict(self):
        return {"tau_v": self.tau_v, "tau_w": self.tau_w, "k_v": self.k_v, "k_w": self.k_w}


def f_known(s, u, prm):
    """s (..., 3), u (..., 2), prm: KnownParams -> s_dot (..., 3)."""
    ds = np.empty_like(s)
    ds[..., 0] = (prm.k_v * u[..., 0] - s[..., 0]) / prm.tau_v
    ds[..., 1] = -s[..., 1] / prm.tau_v
    ds[..., 2] = (prm.k_w * u[..., 1] - s[..., 2]) / prm.tau_w
    return ds


def _pose_dot(pose, s):
    th = pose[..., 2]
    c, sn = np.cos(th), np.sin(th)
    return np.stack([s[..., 0] * c - s[..., 1] * sn,
                     s[..., 0] * sn + s[..., 1] * c,
                     s[..., 2]], axis=-1)


def rollout(s0, pose0, u, dt, prm, residual=None, z=None):
    """
    Integrate f_known (+ optional residual) open loop.

    s0 (W, 3), pose0 (W, 3), u (W, L, 2), z (W, L, F) or None.
    residual(s, u, z) -> (W, 3) extra s_dot, or None for f_known alone.
    Returns predicted s (W, L, 3) and pose (W, L, 3); index 0 is the start.
    """
    W, L, _ = u.shape
    S = np.empty((W, L, 3))
    P = np.empty((W, L, 3))
    S[:, 0], P[:, 0] = s0, pose0

    def deriv(s, uk, zk):
        d = f_known(s, uk, prm)
        if residual is not None:
            d = d + residual(s, uk, zk)
        return d

    s, p = s0.copy(), pose0.copy()
    for k in range(L - 1):
        uk = u[:, k]
        zk = None if z is None else z[:, k]
        # RK4 on the joint (s, pose) state with u, z held over the step
        k1s = deriv(s, uk, zk);                 k1p = _pose_dot(p, s)
        s2 = s + 0.5 * dt * k1s;                p2 = p + 0.5 * dt * k1p
        k2s = deriv(s2, uk, zk);                k2p = _pose_dot(p2, s2)
        s3 = s + 0.5 * dt * k2s;                p3 = p + 0.5 * dt * k2p
        k3s = deriv(s3, uk, zk);                k3p = _pose_dot(p3, s3)
        s4 = s + dt * k3s;                      p4 = p + dt * k3p
        k4s = deriv(s4, uk, zk);                k4p = _pose_dot(p4, s4)
        s = s + dt / 6 * (k1s + 2 * k2s + 2 * k3s + k4s)
        p = p + dt / 6 * (k1p + 2 * k2p + 2 * k3p + k4p)
        S[:, k + 1], P[:, k + 1] = s, p
    return S, P


def fit_known(window_sets, dt, taus=None, fit_gain=True):
    """
    Output-error fit of (tau, k) for the v and omega channels.

    window_sets: list of dicts from data.windows().  For each candidate tau
    the lag is rolled out from each window's first sample; the response is
    x = x_free + k * x_forced, so the best gain k for that tau is a closed-form
    least-squares fit.  v and omega decouple in f_known, so each channel is
    fitted independently.  Returns (KnownParams, curves) where curves holds
    the RMSE for every candidate tau (for plotting).
    """
    if taus is None:
        taus = np.geomspace(0.01, 3.0, 80)
    s = np.concatenate([w["s"] for w in window_sets])
    u = np.concatenate([w["u"] for w in window_sets])

    def channel(meas, cmd, tau):
        alpha = 1.0 - np.exp(-dt / tau)   # exact ZOH discretisation
        free = np.empty_like(meas); forced = np.empty_like(meas)
        free[:, 0], forced[:, 0] = meas[:, 0], 0.0
        for k in range(meas.shape[1] - 1):
            free[:, k + 1]   = free[:, k]   * (1 - alpha)
            forced[:, k + 1] = forced[:, k] * (1 - alpha) + alpha * cmd[:, k]
        if fit_gain:
            r = meas - free
            gain = float(np.sum(r * forced) / max(np.sum(forced * forced), 1e-12))
        else:
            gain = 1.0
        rmse = float(np.sqrt(np.mean((free + gain * forced - meas) ** 2)))
        return rmse, gain

    res_v = [channel(s[:, :, 0], u[:, :, 0], t) for t in taus]
    res_w = [channel(s[:, :, 2], u[:, :, 1], t) for t in taus]
    iv = int(np.argmin([r[0] for r in res_v]))
    iw = int(np.argmin([r[0] for r in res_w]))
    prm = KnownParams(float(taus[iv]), float(taus[iw]), res_v[iv][1], res_w[iw][1])
    curves = {"taus": taus,
              "rmse_v": np.array([r[0] for r in res_v]),
              "rmse_w": np.array([r[0] for r in res_w]),
              "gain_v": np.array([r[1] for r in res_v]),
              "gain_w": np.array([r[1] for r in res_w])}
    return prm, curves


def save_params(path, prm, extra=None):
    d = prm.to_dict()
    if extra:
        d.update(extra)
    with open(path, "w") as f:
        json.dump(d, f, indent=2)


def load_params(path):
    with open(path) as f:
        d = json.load(f)
    return KnownParams(d["tau_v"], d["tau_w"], d.get("k_v", 1.0), d.get("k_w", 1.0))
