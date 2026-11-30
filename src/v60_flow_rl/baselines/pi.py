"""PI baseline: hold measured hold-up (excess unaccounted mass) at a setpoint by modulating q_ref.
Uses only policy observations. Integral acts on a mass signal (low noise), not a differentiated rate."""
from __future__ import annotations

import numpy as np

from ..env import OBS_IDX


class PIBaseline:
    def __init__(self, q_nom: float = 3.5, target: float = 30.0, kp: float = 0.05,
                 ki: float = 0.005, q_min: float = 0.5, q_max: float = 6.0):
        self.q_nom, self.target, self.kp, self.ki = q_nom, target, kp, ki
        self.q_min, self.q_max = q_min, q_max
        self.reset()

    def reset(self) -> None:
        self.I = 0.0

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        if obs[OBS_IDX["guard_inhibit"]] > 0.5:         # guard vetoes anyway; freeze integrator
            return np.array([0.0], dtype=np.float32)
        e = self.target - obs[OBS_IDX["excess"]] * 100.0   # grams of headroom
        u = self.q_nom + self.kp * e + self.ki * self.I
        sat = (u >= self.q_max and e > 0) or (u <= 0.0 and e < 0)
        if not sat:                                      # conditional-integration anti-windup
            self.I = float(np.clip(self.I + e, -400.0, 400.0))   # dt = 1 s
        u = float(np.clip(self.q_nom + self.kp * e + self.ki * self.I, 0.0, self.q_max))
        return np.array([0.0 if u < self.q_min else u], dtype=np.float32)


class ConstantFlow:
    def __init__(self, q: float):
        self.q = q

    def reset(self) -> None:
        pass

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        return np.array([self.q], dtype=np.float32)
