"""B1: disturbance observer on the body twist.

The twist is measured directly (VO forward speed, gyro yaw rate), so the observer
reduces to a first-order low-pass filter of the residual (lecture 17, slides 22-23):

    d_hat <- d_hat + alpha * dt * (y - A_nom u - d_hat)
"""

import numpy as np

from baselines.models.base import TwistModel


class DOBModel(TwistModel):
    name = "B1"

    def __init__(self, alpha):
        super().__init__()
        self.alpha = alpha

    def update(self, measured_twist, u_for_v, u_for_w, dt):
        predicted = np.array([self.A[0] @ u_for_v, self.A[1] @ u_for_w])
        residual = np.asarray(measured_twist) - predicted
        gain = min(1.0, self.alpha * dt)
        self.b = self.b + gain * (residual - self.b)
