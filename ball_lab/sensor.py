"""Sensor interventions only affect policy inputs, never the physics state."""

from collections import deque
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Experiment:
    delay_ms: int = 0
    noise_mm: float = 0
    predict: bool = False
    mask: str = "none"
    kick: float = 0
    seed: int = 0
    seconds: float = 30

    def __post_init__(self):
        if self.delay_ms < 0 or self.delay_ms % 20:
            raise ValueError("Delay must be a nonnegative multiple of 20 ms")
        if (
            not 0.02 <= self.seconds <= 30
            or self.noise_mm < 0
            or not np.isfinite([self.kick, self.noise_mm]).all()
        ):
            raise ValueError("Invalid duration, kick or noise")
        if self.mask not in ("none", "position", "velocity", "both"):
            raise ValueError("Unknown mask")
        if self.predict and self.mask != "none":
            raise ValueError("Prediction and masking are separate experiments")


class Sensor:
    """Sample a 2D ball offset and 6D velocity at 50 Hz. Noise is per axis."""

    def __init__(self, cfg):
        self.cfg = cfg
        self.buffer = deque(maxlen=1 + cfg.delay_ms // 20)
        self.rng = np.random.default_rng(cfg.seed)

    def read(self, q, v):
        rel = q[:2].astype(np.float32) - q[19:21].astype(np.float32)
        if self.cfg.noise_mm:
            rel += self.rng.normal(0, self.cfg.noise_mm / 1000, 2)
        self.buffer.append((rel.copy(), v[18:24].copy(), v[:2] - v[18:20]))
        offset, speed, rate = self.buffer[0]
        if self.cfg.predict:
            offset = offset + rate * ((len(self.buffer) - 1) * 0.02)
        if self.cfg.mask in ("position", "both"):
            offset = np.array([-0.04, 0.0])
        if self.cfg.mask in ("velocity", "both"):
            speed = np.zeros(6)
        return offset, speed
