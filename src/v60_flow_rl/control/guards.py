"""Deterministic guard: veto only, driven by measured signals. Hysteresis + min hold + trend abort."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class GuardConfig:
    abs_frac: float = 0.7        # nominal absorption fraction (guard's belief, not the truth)
    abs_cap: float = 34.0
    h_trip: float = 110.0        # excess unaccounted mass: hard trip
    h_stall: float = 60.0        # ...or this much with no drainage
    h_clear: float = 70.0
    q_stall: float = 0.3         # g/s
    t_trip: float = 2.0
    t_hold: float = 5.0
    abort_window: float = 30.0   # s of persistent inhibit with no recovery -> abort
    abort_min_drop: float = 2.0  # g


class Guard:
    def __init__(self, cfg: GuardConfig):
        self.cfg = cfg
        self.reset()

    def reset(self) -> None:
        self.inhibit = False
        self.hold_rem = 0.0
        self.cond_t = 0.0
        self.since_trip = 999.0
        self.trips = 0
        self.inhibit_time = 0.0
        self._ex_hist: list[float] = []

    def allowance(self, m_in_meas: float) -> float:
        return min(self.cfg.abs_frac * max(m_in_meas, 0.0), self.cfg.abs_cap)

    def update(self, dt: float, excess: float, q_out_hat: float) -> bool:
        """Call every substep. Returns True on the substep a trip happens."""
        c = self.cfg
        self.since_trip = min(self.since_trip + dt, 999.0)
        if not self.inhibit:
            cond = excess > c.h_trip or (excess > c.h_stall and q_out_hat < c.q_stall)
            self.cond_t = self.cond_t + dt if cond else 0.0
            if self.cond_t >= c.t_trip - 1e-9:
                self.inhibit, self.hold_rem, self.cond_t = True, c.t_hold, 0.0
                self.since_trip = 0.0
                self.trips += 1
                self._ex_hist = []
                return True
        else:
            self.hold_rem = max(0.0, self.hold_rem - dt)
            self.inhibit_time += dt
            if self.hold_rem <= 0.0 and excess < c.h_clear:
                self.inhibit = False
        return False

    def policy_tick(self, excess: float) -> bool:
        """Call at the policy rate. True -> persistent inhibit with no recovery trend (abort)."""
        if not self.inhibit:
            self._ex_hist = []
            return False
        self._ex_hist.append(excess)
        w = int(self.cfg.abort_window)
        return len(self._ex_hist) > w and self._ex_hist[-1] > self._ex_hist[-1 - w] - self.cfg.abort_min_drop
