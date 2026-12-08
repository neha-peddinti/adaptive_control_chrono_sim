"""Twist-model interface shared by all baselines.

Every model predicts the achieved body twist from the side wheel speeds
u = [wheel_L, wheel_R] (rad/s) in the same affine form

    [v, omega] = A @ u + b

so one MPC (parameters A, b) serves every baseline:
  B0  nominal:        A = no-slip diff-drive, b = 0
  B1  DOB:            A = nominal, b = filtered residual d_hat(t)
  B2a fixed slip:     A = least-squares fit, b = 0
  B2b online slip:    A = recursive least squares, b = 0
"""

import numpy as np

from baselines.common import TRACK_WIDTH, WHEEL_RADIUS


def nominal_A(r=WHEEL_RADIUS, track=TRACK_WIDTH):
    return r * np.array([[0.5, 0.5], [-1.0 / track, 1.0 / track]])


def wheel_to_twist(u, r=WHEEL_RADIUS, track=TRACK_WIDTH):
    return nominal_A(r, track) @ np.asarray(u, float)


def twist_to_wheel(twist, r=WHEEL_RADIUS, track=TRACK_WIDTH):
    return np.linalg.solve(nominal_A(r, track), np.asarray(twist, float))


class TwistModel:
    name = "base"

    def __init__(self):
        self.A = nominal_A()
        self.b = np.zeros(2)

    def params(self):
        return self.A.copy(), self.b.copy()

    def twist(self, u):
        return self.A @ np.asarray(u, float) + self.b

    def update(self, measured_twist, u_for_v, u_for_w, dt):
        """Called once per control step with time-aligned measurements. Static by default."""

    def state(self):
        """Values logged every step."""
        return {"A00": self.A[0, 0], "A01": self.A[0, 1], "A10": self.A[1, 0],
                "A11": self.A[1, 1], "b0": self.b[0], "b1": self.b[1]}
