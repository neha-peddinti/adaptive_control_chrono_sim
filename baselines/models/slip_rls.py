"""B2b: the B2a slip model with A updated online by recursive least squares.

Each output row (v, omega) has its own regressor (the time-aligned wheel speeds)
and covariance. Forgetting factor lambda lets A track changing terrain. When the
regressor stops varying (e.g. a steady arc), forgetting would blow up P in the
unexcited direction; forgetting is therefore paused while trace(P) > p_trace_max.
"""

import numpy as np

from baselines.models.base import TwistModel
from baselines.models.slip_ls import load_theta


class SlipRLSModel(TwistModel):
    name = "B2b"

    def __init__(self, theta_file, forgetting, p0, p_trace_max, min_wheel_speed):
        super().__init__()
        self.A = load_theta(theta_file)
        self.lam = forgetting
        self.P = [p0 * np.eye(2), p0 * np.eye(2)]
        self.p_trace_max = p_trace_max
        self.min_wheel_speed = min_wheel_speed
        self.updated = 0

    def update(self, measured_twist, u_for_v, u_for_w, dt):
        self.updated = 0
        for row, (phi, y) in enumerate(((u_for_v, measured_twist[0]), (u_for_w, measured_twist[1]))):
            phi = np.asarray(phi, float)
            if np.max(np.abs(phi)) < self.min_wheel_speed:
                continue
            P = self.P[row]
            lam = self.lam if np.trace(P) < self.p_trace_max else 1.0
            k = P @ phi / (lam + phi @ P @ phi)
            self.A[row] = self.A[row] + k * (y - self.A[row] @ phi)
            self.P[row] = (P - np.outer(k, phi @ P)) / lam
            self.updated += 1

    def state(self):
        s = super().state()
        s.update({"trP_v": np.trace(self.P[0]), "trP_w": np.trace(self.P[1]), "rls_updated": self.updated})
        return s
