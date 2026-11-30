"""Scale model: 10 Hz noisy readings + slow carafe drift. Everything downstream uses these."""
from __future__ import annotations

from collections import deque

import numpy as np


class Sensors:
    def __init__(self, rng: np.random.Generator, sample_dt: float, rand_scale: float = 1.0):
        s = rand_scale
        self.rng = rng
        self.dt = sample_dt
        self.sig_res = 0.2 * float(np.exp(0.3 * s * rng.standard_normal()))
        self.sig_cup = 0.2 * float(np.exp(0.3 * s * rng.standard_normal()))
        self.drift = float(s * rng.uniform(-0.005, 0.005))  # g/s on the carafe cell
        n = int(round(60.0 / sample_dt))
        self.in_hist: deque[float] = deque(maxlen=n)
        self.cup_hist: deque[float] = deque(maxlen=n)

    def sample(self, t: float, m_in_true: float, m_out_true: float) -> None:
        self.in_hist.append(m_in_true + self.sig_res * self.rng.standard_normal())
        self.cup_hist.append(m_out_true + self.drift * t + self.sig_cup * self.rng.standard_normal())

    def mean_last(self, hist: deque, seconds: float) -> float:
        n = max(1, int(round(seconds / self.dt)))
        arr = list(hist)[-n:]
        return float(np.mean(arr)) if arr else 0.0

    def out_rate(self, seconds: float = 5.0) -> float:
        """Least-squares slope of carafe mass over the last `seconds` (g/s)."""
        n = int(round(seconds / self.dt)) + 1
        y = np.asarray(list(self.cup_hist)[-n:])
        if len(y) < 10:
            return 0.0
        x = np.arange(len(y)) * self.dt
        x = x - x.mean()
        return float((x * (y - y.mean())).sum() / (x * x).sum())

    def window_rate(self, window: float = 10.0, avg: float = 1.0) -> float | None:
        """Mean carafe rate over `window`, from 1 s means at each end. None if not enough history."""
        n_w = int(round(window / self.dt))
        n_a = max(1, int(round(avg / self.dt)))
        if len(self.cup_hist) < n_w:
            return None
        a = list(self.cup_hist)[-n_w:]
        return (float(np.mean(a[-n_a:])) - float(np.mean(a[:n_a]))) / ((n_w - n_a) * self.dt)
