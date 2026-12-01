"""B2a: lumped-parameter slip model fit offline by least squares.

    v     = A00 * wheel_L + A01 * wheel_R
    omega = A10 * wheel_L + A11 * wheel_R

Linear in the parameters, so each output row is a bounded least-squares problem
(lecture 17, slides 5-6). No slip gives A = r * [[1/2, 1/2], [-1/B, 1/B]].
"""

import numpy as np
from scipy.optimize import lsq_linear

from baselines.common import TRACK_WIDTH, WHEEL_RADIUS, load_json, resolve
from baselines.models.base import TwistModel, nominal_A

# Physical bounds: slip can only reduce forward speed; yaw coefficients keep their signs.
R = WHEEL_RADIUS
BOUNDS_V = ([0.0, 0.0], [0.6 * R, 0.6 * R])
BOUNDS_W = ([-2.0 * R / TRACK_WIDTH, 0.0], [0.0, 2.0 * R / TRACK_WIDTH])


def fit(phi_v, y_v, phi_w, y_w):
    """phi_*: (N, 2) wheel speeds [L, R]; y_v, y_w: (N,) measured v, omega."""
    rv = lsq_linear(phi_v, y_v, bounds=BOUNDS_V)
    rw = lsq_linear(phi_w, y_w, bounds=BOUNDS_W)
    A = np.vstack([rv.x, rw.x])
    diag = diagnostics(A, phi_v, y_v, phi_w, y_w)
    return A, diag


def diagnostics(A, phi_v, y_v, phi_w, y_w):
    res_v = y_v - phi_v @ A[0]
    res_w = y_w - phi_w @ A[1]
    nom = nominal_A()
    width = A[1, 1] - A[1, 0]
    return {
        "n_samples": int(len(y_v)),
        "rms_residual_v": float(np.sqrt(np.mean(res_v ** 2))),
        "rms_residual_w": float(np.sqrt(np.mean(res_w ** 2))),
        "rms_nominal_v": float(np.sqrt(np.mean((y_v - phi_v @ nom[0]) ** 2))),
        "rms_nominal_w": float(np.sqrt(np.mean((y_w - phi_w @ nom[1]) ** 2))),
        "cond_v": float(np.linalg.cond(phi_v.T @ phi_v)),
        "cond_w": float(np.linalg.cond(phi_w.T @ phi_w)),
        "slip_left": float(1.0 - A[0, 0] / nom[0, 0]),
        "slip_right": float(1.0 - A[0, 1] / nom[0, 1]),
        "effective_track_width": float(2.0 * R / width) if width > 0 else float("inf"),
    }


class SlipLSModel(TwistModel):
    name = "B2a"

    def __init__(self, theta_file):
        super().__init__()
        self.A = load_theta(theta_file)


def load_theta(theta_file):
    path = resolve(theta_file)
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Fit the slip model first: python3 -m baselines.runs.fit_slip_model")
    return np.array(load_json(path)["A"], float)
