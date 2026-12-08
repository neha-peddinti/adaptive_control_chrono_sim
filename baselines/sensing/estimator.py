"""Pose estimator shared by all baselines: gyro heading + visual-odometry translation.

Also provides time-aligned (measured twist, wheel speed) pairs for the model
updates: VO arrives `latency` steps late, so the forward-speed measurement is
paired with the encoder reading from the same (delayed) step, while the gyro
yaw rate is paired with the current encoder reading.
"""

import math
from collections import deque

import numpy as np


class Estimator:
    def __init__(self, start_pose, dt, vo_latency_steps):
        self.x, self.y, self.yaw = start_pose
        self.dt = dt
        self.gyro_bias = 0.0
        self._calib = []
        self._enc_hist = deque([np.zeros(2)] * (vo_latency_steps + 1), maxlen=vo_latency_steps + 1)
        self.v = 0.0
        self.w = 0.0

    # ---- standstill gyro bias calibration ----
    def add_calibration(self, meas):
        """Standstill step: collect gyro samples for the bias; heading held fixed, but any
        residual motion seen by VO is still integrated so the position stays consistent."""
        self._calib.append(meas["gyro"])
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        self.x += self.dt * (c * meas["vo_fwd"] - s * meas["vo_lat"])
        self.y += self.dt * (s * meas["vo_fwd"] + c * meas["vo_lat"])
        self._enc_hist.append(np.array([meas["enc_L"], meas["enc_R"]]))

    def finish_calibration(self):
        if self._calib:
            self.gyro_bias = float(np.mean(self._calib))

    # ---- dead reckoning ----
    def update(self, meas):
        self.w = meas["gyro"] - self.gyro_bias
        self.v = meas["vo_fwd"]
        v_lat = meas["vo_lat"]
        yaw_mid = self.yaw + 0.5 * self.w * self.dt
        c, s = math.cos(yaw_mid), math.sin(yaw_mid)
        self.x += self.dt * (c * self.v - s * v_lat)
        self.y += self.dt * (s * self.v + c * v_lat)
        self.yaw += self.w * self.dt
        self._enc_hist.append(np.array([meas["enc_L"], meas["enc_R"]]))

    def pose(self):
        return np.array([self.x, self.y, self.yaw])

    def model_pairs(self):
        """((v_meas, w_meas), wheel speeds paired with v, wheel speeds paired with w)."""
        return (self.v, self.w), self._enc_hist[0].copy(), self._enc_hist[-1].copy()
