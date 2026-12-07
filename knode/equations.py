#!/usr/bin/env python3
"""
Render the model equations as white-background PNGs (matplotlib mathtext, no
LaTeX install needed) and write the same equations as LaTeX source.

  eq_f_known.png   nominal twist dynamics f_known (+ pose kinematics, fitted values)
  eq_knode.png     KNODE: residual model, context, RK4 update, training loss,
                   corrective-twist MPC (MPPI) update
  eq_dob.png       disturbance observer, as implemented in main's baselines (B1)
  equations.tex    LaTeX source of all three

Usage:  ~/knode-venv/bin/python -m knode.equations
Writes to data_collection/plots/knode/equations/
"""

import json
import os

from knode.compare import PLOT_DIR

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(PLOT_DIR, "equations")

fk = json.load(open(os.path.join(HERE, "f_known.json")))
P = dict(tv=fk["tau_v"], kv=fk["k_v"], tw=fk["tau_w"], kw=fk["k_w"])

# Each block: (title, [(kind, text)]) ; kind "eq" = display maths, "txt" = note
F_KNOWN = ("Nominal model  $f_{\\mathrm{known}}$", [
    ("txt", r"state  $\mathbf{s}=[v,\ v_y,\ \omega]^\top$ (body twist),   "
            r"command  $\mathbf{u}=[v_{\mathrm{cmd}},\ \omega_{\mathrm{cmd}}]^\top$"),
    ("eq", r"$\dot{v} = \frac{k_v\, v_{\mathrm{cmd}} - v}{\tau_v}$"),
    ("eq", r"$\dot{v}_y = -\frac{v_y}{\tau_v}$"),
    ("eq", r"$\dot{\omega} = \frac{k_\omega\, \omega_{\mathrm{cmd}} - \omega}{\tau_\omega}$"),
    ("txt", "pose kinematics (world frame, heading $\\psi$):"),
    ("eq", r"$\dot{X} = v\cos\psi - v_y \sin\psi, \quad \dot{Y} = v\sin\psi + v_y\cos\psi, "
           r"\quad \dot{\psi} = \omega$"),
    ("txt", f"fitted on the training map:  $\\tau_v = {P['tv']:.3f}$ s,  $k_v = {P['kv']:.3f}$,  "
            f"$\\tau_\\omega = {P['tw']:.3f}$ s,  $k_\\omega = {P['kw']:.3f}$"),
    ("txt", r"(ideal diff drive is $k_v = k_\omega = 1,\ \tau \to 0$; skid steer reaches ~28% of the commanded yaw rate)"),
])

KNODE = ("KNODE (known model + learned residual)", [
    ("eq", r"$\dot{\mathbf{s}} = f_{\mathrm{known}}(\mathbf{s},\mathbf{u}) + "
           r"f_\theta(\mathbf{s},\mathbf{u},\mathbf{c})$"),
    ("eq", r"$f_\theta = \boldsymbol{\sigma}_{\mathrm{out}} \odot \mathrm{MLP}_\theta(\tilde{\mathbf{x}}), "
           r"\quad \tilde{\mathbf{x}} = (\mathbf{x} - \boldsymbol{\mu}_x) \oslash \boldsymbol{\sigma}_x, "
           r"\quad \mathbf{x} = [\mathbf{s};\ \mathbf{u};\ \mathbf{c}]$"),
    ("eq", r"$\mathbf{h}_1 = \tanh(W_1\tilde{\mathbf{x}} + \mathbf{b}_1), \quad "
           r"\mathbf{h}_2 = \tanh(W_2\mathbf{h}_1 + \mathbf{b}_2), \quad "
           r"\mathrm{MLP}_\theta = W_3\mathbf{h}_2 + \mathbf{b}_3 \quad (W_3, \mathbf{b}_3 = 0 \ \mathrm{at\ init})$"),
    ("txt", "context: mean proprioception over the last 0.5 s (wheel torques, wheel speeds, per-side longitudinal slip $\\xi$), held over the prediction"),
    ("eqt", r"$\mathbf{c}_k = \frac{1}{N}\sum_{j=0}^{N-1} \mathbf{z}_{k-j}, \quad N = 25, \quad "
           r"\mathbf{z} = [\tau_{1..4},\ \omega_{w,1..4},\ \xi_L,\ \xi_R]$"),
    ("eq", r"$\xi_L = \frac{r}{2}(\omega_{w,1}+\omega_{w,3}) - (v - \omega \frac{W}{2}), \quad "
           r"\xi_R = \frac{r}{2}(\omega_{w,2}+\omega_{w,4}) - (v + \omega \frac{W}{2})$"),
    ("txt", r"update (RK4, $\Delta t = 0.02$ s, $\mathbf{u}_k$ and $\mathbf{c}$ held;  "
            r"$F(\mathbf{s}) = f_{\mathrm{known}} + f_\theta$):"),
    ("eq", r"$\mathbf{k}_1 = F(\mathbf{s}_k), \ \ \mathbf{k}_2 = F(\mathbf{s}_k + \frac{\Delta t}{2}\mathbf{k}_1), "
           r"\ \ \mathbf{k}_3 = F(\mathbf{s}_k + \frac{\Delta t}{2}\mathbf{k}_2), "
           r"\ \ \mathbf{k}_4 = F(\mathbf{s}_k + \Delta t\, \mathbf{k}_3)$"),
    ("eq", r"$\mathbf{s}_{k+1} = \mathbf{s}_k + \frac{\Delta t}{6}"
           r"(\mathbf{k}_1 + 2\mathbf{k}_2 + 2\mathbf{k}_3 + \mathbf{k}_4)$"),
    ("txt", "training (multiple shooting over 2 s windows, $L = 100$ steps, from the measured $\\mathbf{s}_0$):"),
    ("eqt", r"$\mathcal{L}(\theta) = \frac{1}{|\mathcal{W}|\,L}\sum_{w \in \mathcal{W}}\sum_{k=1}^{L}"
           r"\left\| (\hat{\mathbf{s}}_k^{(w)} - \mathbf{s}_k^{(w)}) \oslash \boldsymbol{\sigma}_s \right\|^2$"),
    ("txt", "corrective twist: MPPI over $\\Delta\\mathbf{u}$ (2 s horizon, 0.1 s blocks), "
            "base controller re-run on the predicted pose:"),
    ("eq", r"$\mathbf{u}_k = \mathbf{u}_{\mathrm{nom}}(\mathbf{p}_k) + \Delta\mathbf{u}_k$"),
    ("eqt", r"$J = \sum_{k=1}^{H} \left[ w_p\|\mathbf{p}_k - \mathbf{p}_k^{\mathrm{ref}}\|^2 + "
            r"w_\psi(\psi_k - \psi_k^{\mathrm{ref}})^2 \right] + \sum_b \left[ \Delta\mathbf{u}_b^\top W_c\, \Delta\mathbf{u}_b + "
            r"\delta\mathbf{u}_b^\top W_d\, \delta\mathbf{u}_b \right], \quad "
            r"\delta\mathbf{u}_b = \Delta\mathbf{u}_b - \Delta\mathbf{u}_{b-1}$"),
    ("eqt", r"$\Delta\mathbf{u} \leftarrow \sum_i w_i\, \Delta\mathbf{u}^{(i)}, \quad "
           r"w_i = \frac{\exp(-(J_i - J_{\min})/\lambda)}{\sum_j \exp(-(J_j - J_{\min})/\lambda)}$"),
])

DOB = ("Disturbance observer (baseline B1 on main)", [
    ("txt", r"wheel-speed input  $\mathbf{u} = [\omega_L,\ \omega_R]^\top$,  twist  $\mathbf{y} = [v,\ \omega]^\top$ "
            r"measured (VO forward speed, gyro yaw rate)"),
    ("eq", r"$\mathbf{y} = A_{\mathrm{nom}}\mathbf{u} + \mathbf{d}, \quad "
           r"A_{\mathrm{nom}}\mathbf{u} = \left[\ \frac{r}{2}(\omega_L + \omega_R),\ \ "
           r"\frac{r}{W}(\omega_R - \omega_L)\ \right]^\top$  (no-slip diff drive)"),
    ("txt", r"observer: first-order low-pass filter of the model residual"),
    ("eq", r"$\dot{\hat{\mathbf{d}}} = \alpha\,(\mathbf{y} - A_{\mathrm{nom}}\mathbf{u} - \hat{\mathbf{d}}) "
           r"\quad \Rightarrow \quad \hat{\mathbf{d}}(s) = \frac{\alpha}{s+\alpha}\,\mathbf{d}(s)$"),
    ("txt", r"discrete update (control period $\Delta t = 0.1$ s, $\alpha = 2\ \mathrm{s}^{-1}$):"),
    ("eq", r"$\hat{\mathbf{d}}_{k+1} = \hat{\mathbf{d}}_k + \min(1,\ \alpha\Delta t)\,"
           r"(\mathbf{y}_k - A_{\mathrm{nom}}\mathbf{u}_k - \hat{\mathbf{d}}_k)$"),
    ("txt", r"MPC prediction (disturbance held constant over the 1.5 s horizon):"),
    ("eq", r"$\hat{\mathbf{y}}_{k+j} = A_{\mathrm{nom}}\mathbf{u}_{k+j} + \hat{\mathbf{d}}_k, \quad j = 0,\dots,H-1$"),
])


def render(block, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    title, lines = block
    H = {"eq": 0.62, "eqt": 1.0, "txt": 0.36}
    h = 0.75 + sum(H[k] for k, _ in lines)
    fig = plt.figure(figsize=(13, h), facecolor="white")
    y = 1 - 0.5 / h
    fig.text(0.02, y, title, fontsize=17, fontweight="bold", va="center", color="#1f1f1f")
    y -= 0.55 / h
    for kind, t in lines:
        dy = H[kind] / h
        if kind in ("eq", "eqt"):
            fig.text(0.06, y - dy / 2, t, fontsize=17, va="center", color="#1f1f1f")
        else:
            fig.text(0.02, y - dy / 2, t, fontsize=11.5, va="center", color="#5c5c5c")
        y -= dy
    fig.savefig(path, dpi=200, facecolor="white", bbox_inches="tight", pad_inches=0.2)
    plt.close(fig)
    print(f"wrote {path}")


TEX = r"""%% Generated by knode/equations.py
\section*{Nominal model $f_{\mathrm{known}}$}
State $\mathbf{s}=[v,\,v_y,\,\omega]^\top$, command $\mathbf{u}=[v_{\mathrm{cmd}},\,\omega_{\mathrm{cmd}}]^\top$:
\begin{align}
  \dot v &= \frac{k_v v_{\mathrm{cmd}} - v}{\tau_v}, \qquad
  \dot v_y = -\frac{v_y}{\tau_v}, \qquad
  \dot\omega = \frac{k_\omega \omega_{\mathrm{cmd}} - \omega}{\tau_\omega}, \\
  \dot X &= v\cos\psi - v_y\sin\psi, \qquad \dot Y = v\sin\psi + v_y\cos\psi, \qquad \dot\psi = \omega,
\end{align}
with $\tau_v = %(tv).3f$\,s, $k_v = %(kv).3f$, $\tau_\omega = %(tw).3f$\,s, $k_\omega = %(kw).3f$.

\section*{KNODE}
\begin{align}
  \dot{\mathbf{s}} &= f_{\mathrm{known}}(\mathbf{s},\mathbf{u}) + f_\theta(\mathbf{s},\mathbf{u},\mathbf{c}), \qquad
  f_\theta = \boldsymbol\sigma_{\mathrm{out}} \odot \mathrm{MLP}_\theta\!\left((\mathbf{x}-\boldsymbol\mu_x)\oslash\boldsymbol\sigma_x\right),
  \quad \mathbf{x} = [\mathbf{s};\mathbf{u};\mathbf{c}], \\
  \mathbf{c}_k &= \frac{1}{N}\sum_{j=0}^{N-1}\mathbf{z}_{k-j}, \quad N = 25, \quad
  \mathbf{z} = [\tau_{1..4},\,\omega_{w,1..4},\,\xi_L,\,\xi_R], \\
  \xi_L &= \tfrac{r}{2}(\omega_{w,1}+\omega_{w,3}) - (v - \omega\tfrac{W}{2}), \qquad
  \xi_R = \tfrac{r}{2}(\omega_{w,2}+\omega_{w,4}) - (v + \omega\tfrac{W}{2}), \\
  \mathbf{s}_{k+1} &= \mathbf{s}_k + \tfrac{\Delta t}{6}(\mathbf{k}_1 + 2\mathbf{k}_2 + 2\mathbf{k}_3 + \mathbf{k}_4),
  \quad \mathbf{k}_1 = F(\mathbf{s}_k),\ \mathbf{k}_{2,3} = F(\mathbf{s}_k + \tfrac{\Delta t}{2}\mathbf{k}_{1,2}),\
  \mathbf{k}_4 = F(\mathbf{s}_k + \Delta t\,\mathbf{k}_3), \\
  \mathcal{L}(\theta) &= \frac{1}{|\mathcal W|L}\sum_{w\in\mathcal W}\sum_{k=1}^{L}
  \left\|(\hat{\mathbf{s}}^{(w)}_k - \mathbf{s}^{(w)}_k)\oslash\boldsymbol\sigma_s\right\|^2, \\
  \mathbf{u}_k &= \mathbf{u}_{\mathrm{nom}}(\mathbf{p}_k) + \Delta\mathbf{u}_k, \qquad
  J = \sum_{k=1}^{H} w_p\|\mathbf{p}_k-\mathbf{p}^{\mathrm{ref}}_k\|^2 + w_\psi(\psi_k-\psi^{\mathrm{ref}}_k)^2
  + \sum_b \Delta\mathbf{u}_b^\top W_c\,\Delta\mathbf{u}_b + \delta\mathbf{u}_b^\top W_d\,\delta\mathbf{u}_b, \\
  \Delta\mathbf{u} &\leftarrow \sum_i w_i\,\Delta\mathbf{u}^{(i)}, \qquad
  w_i = \frac{e^{-(J_i-J_{\min})/\lambda}}{\sum_j e^{-(J_j-J_{\min})/\lambda}},
\end{align}
with $F = f_{\mathrm{known}} + f_\theta$, $\Delta t = 0.02$\,s, $L = 100$, and
$\delta\mathbf{u}_b = \Delta\mathbf{u}_b - \Delta\mathbf{u}_{b-1}$.

\section*{Disturbance observer (baseline B1)}
Wheel speeds $\mathbf{u} = [\omega_L,\omega_R]^\top$, measured twist $\mathbf{y} = [v,\omega]^\top$:
\begin{align}
  \mathbf{y} &= A_{\mathrm{nom}}\mathbf{u} + \mathbf{d}, \qquad
  A_{\mathrm{nom}} = r\begin{bmatrix} 1/2 & 1/2 \\ -1/W & 1/W \end{bmatrix}, \\
  \dot{\hat{\mathbf{d}}} &= \alpha(\mathbf{y} - A_{\mathrm{nom}}\mathbf{u} - \hat{\mathbf{d}})
  \;\Rightarrow\; \hat{\mathbf{d}}(s) = \frac{\alpha}{s+\alpha}\mathbf{d}(s), \\
  \hat{\mathbf{d}}_{k+1} &= \hat{\mathbf{d}}_k + \min(1,\alpha\Delta t)\,(\mathbf{y}_k - A_{\mathrm{nom}}\mathbf{u}_k - \hat{\mathbf{d}}_k), \\
  \hat{\mathbf{y}}_{k+j} &= A_{\mathrm{nom}}\mathbf{u}_{k+j} + \hat{\mathbf{d}}_k, \qquad j = 0,\dots,H-1,
\end{align}
with $\alpha = 2\,\mathrm{s}^{-1}$ and $\Delta t = 0.1$\,s.
"""


def main():
    os.makedirs(OUT, exist_ok=True)
    render(F_KNOWN, os.path.join(OUT, "eq_f_known.png"))
    render(KNODE, os.path.join(OUT, "eq_knode.png"))
    render(DOB, os.path.join(OUT, "eq_dob.png"))
    with open(os.path.join(OUT, "equations.tex"), "w") as f:
        f.write(TEX % P)
    print(f"wrote {os.path.join(OUT, 'equations.tex')}")


if __name__ == "__main__":
    main()
