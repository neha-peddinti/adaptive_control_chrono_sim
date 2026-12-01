"""Simulated sensors: turn ground truth from the sim into noisy measurements.

Everything is sampled once per control step. noise_scale multiplies every noise
term (0 = perfect sensing; quantization and VO latency remain).
"""

import math
from collections import deque

import numpy as np

from baselines.common import wrap_angle


class Encoders:
    """Wheel angle -> wheel speed. Quantized; cannot observe slip."""

    def __init__(self, cfg):
        self.res = 2 * math.pi / cfg["counts_per_rev"]
        self.prev = None

    def measure(self, angles, dt):
        q = np.round(np.asarray(angles) / self.res) * self.res
        if self.prev is None:
            speeds = np.zeros(4)
        else:
            speeds = np.array([wrap_angle(a - b) for a, b in zip(q, self.prev)]) / dt
        self.prev = q
        return speeds


class Gyro:
    """Body yaw rate + constant bias + slow bias drift + white noise."""

    def __init__(self, cfg, scale, rng):
        self.rng = rng
        self.noise = cfg["noise_std"] * scale
        self.walk = cfg["bias_walk_std"] * scale
        self.bias = rng.normal(0.0, cfg["initial_bias_std"] * scale) if scale > 0 else 0.0

    def measure(self, yaw_rate, dt):
        self.bias += self.walk * math.sqrt(dt) * self.rng.normal()
        return yaw_rate + self.bias + self.noise * self.rng.normal()


class VisualOdometry:
    """Body-frame velocity with a per-run scale error, white noise and latency."""

    def __init__(self, cfg, scale, rng):
        self.rng = rng
        self.noise = cfg["speed_noise_std"] * scale
        self.scale = 1.0 + (rng.normal(0.0, cfg["scale_error_std"] * scale) if scale > 0 else 0.0)
        self.latency = int(cfg["latency_steps"])
        self.buffer = deque()

    def measure(self, v_fwd, v_lat):
        self.buffer.append((self.scale * v_fwd + self.noise * self.rng.normal(),
                            self.scale * v_lat + self.noise * self.rng.normal()))
        if len(self.buffer) > self.latency:
            return self.buffer.popleft()
        return (0.0, 0.0)


class TorqueSensor:
    """Motor torque from current: white noise + quantization. Raw (unfiltered)."""

    def __init__(self, cfg, scale, rng):
        self.rng = rng
        self.noise = cfg["noise_std"] * scale
        self.res = cfg["resolution"]

    def measure(self, torques):
        t = np.asarray(torques) + self.noise * self.rng.normal(size=4)
        return np.round(t / self.res) * self.res


class Sensors:
    def __init__(self, cfg, noise_scale, seed, dt):
        rng = np.random.default_rng(seed)
        self.dt = dt
        self.encoders = Encoders(cfg["encoder"])
        self.gyro = Gyro(cfg["gyro"], noise_scale, rng)
        self.vo = VisualOdometry(cfg["visual_odometry"], noise_scale, rng)
        self.torque = TorqueSensor(cfg["torque"], noise_scale, rng)

    def measure(self, truth):
        wheel = self.encoders.measure([truth[f"w{i}_angle"] for i in range(4)], self.dt)
        vo_fwd, vo_lat = self.vo.measure(truth["v_fwd"], truth["v_lat"])
        torque = self.torque.measure([truth[f"w{i}_torque"] for i in range(4)])
        return {
            "enc": wheel,                                   # 4 wheel speeds, rad/s
            "enc_L": 0.5 * (wheel[0] + wheel[2]),           # left side mean
            "enc_R": 0.5 * (wheel[1] + wheel[3]),           # right side mean
            "gyro": self.gyro.measure(truth["gyro_z"], self.dt),
            "vo_fwd": vo_fwd,
            "vo_lat": vo_lat,
            "torque": torque,
        }
