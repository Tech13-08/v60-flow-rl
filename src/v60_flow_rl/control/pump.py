"""Inner pump controller: step-rate feedforward + cumulative-mass trim + windowed gain estimate.
Uses only INTEGRALS of mass (window means of cumulative signals), never a differentiated scale."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np

MODES = ("none", "trim", "adapt", "full")


@dataclass(frozen=True)
class PumpCtrlConfig:
    kp: float = 0.08          # trim per gram of cumulative mass error (P on mass = I on flow)
    ki: float = 0.0           # optional I on cumulative error
    authority: float = 0.15   # trim limited to +-15%
    adapt_gain: float = 0.3   # EMA step for the gain estimate, per 1 s tick
    g_min: float = 0.8
    g_max: float = 1.2
    lookback: float = 15.0    # s between the two windows used for the gain estimate
    min_dS: float = 8.0       # g of step mass required between windows to update
    mean_win: float = 1.0     # s, window-mean length
    tick_dt: float = 1.0


class PumpController:
    def __init__(self, sample_dt: float, mode: str = "full", cfg: PumpCtrlConfig | None = None):
        assert mode in MODES, mode
        self.cfg, self.dt, self.mode = cfg or PumpCtrlConfig(), sample_dt, mode
        self.use_trim = mode in ("trim", "full")
        self.use_adapt = mode in ("adapt", "full")
        self._n = int(round(60.0 / sample_dt))
        self.reset()

    def reset(self) -> None:
        self.T = 0.0   # cumulative target mass (what we asked for, true grams)
        self.S = 0.0   # cumulative step mass (nominal units)
        self.T_hist: deque[float] = deque(maxlen=self._n)
        self.S_hist: deque[float] = deque(maxlen=self._n)
        self.m, self.I, self.e, self.g_hat = 1.0, 0.0, 0.0, 1.0

    def command(self, q_target: float) -> float:
        """Nominal step-mass rate for a target true flow (g/s)."""
        return 0.0 if q_target <= 0.0 else q_target * self.m / self.g_hat

    def accumulate(self, dT: float, dS: float) -> None:
        self.T += dT
        self.S += dS

    def on_sample(self) -> None:
        """Call in lock-step with every scale sample so window means line up."""
        self.T_hist.append(self.T)
        self.S_hist.append(self.S)

    def tick(self, in_hist) -> None:
        """Call at the policy rate (1 Hz) with the scale's reservoir-reading history."""
        c = self.cfg
        n = max(1, int(round(c.mean_win / self.dt)))
        if len(in_hist) < n or len(self.T_hist) < n:
            return
        M = np.fromiter(in_hist, float)
        T = np.fromiter(self.T_hist, float)
        S = np.fromiter(self.S_hist, float)
        M1 = M[-n:].mean()
        if self.use_trim:
            lim = c.authority / c.kp
            self.e = float(np.clip(T[-n:].mean() - M1, -lim, lim))   # cumulative mass error (same window)
            u = c.kp * self.e + c.ki * self.I
            if c.ki > 0 and abs(u) < c.authority:                    # conditional-integration anti-windup
                self.I = float(np.clip(self.I + self.e * c.tick_dt, -c.authority / c.ki, c.authority / c.ki))
            self.m = 1.0 + float(np.clip(c.kp * self.e + c.ki * self.I, -c.authority, c.authority))
        if self.use_adapt:
            lb = int(round(c.lookback / self.dt))
            if len(M) >= lb + n and len(S) >= lb + n:
                dS = S[-n:].mean() - S[-(lb + n):-lb].mean()
                if dS >= c.min_dS:
                    ratio = (M1 - M[-(lb + n):-lb].mean()) / dS
                    self.g_hat += c.adapt_gain * (float(np.clip(ratio, c.g_min, c.g_max)) - self.g_hat)
