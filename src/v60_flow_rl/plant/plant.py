"""Mass-conserving V60 plant. Invariant (checked in tests, every substep):
   M_in_true = M_out + M_abs + m_free + v_line + m_drip
The pump is commanded in nominal step-mass units s (g/s at calibrated gain 1);
true mass leaving the reservoir = pump_gain(t) * s * dt.
"""
from __future__ import annotations

import numpy as np

from .params import TOTAL_WATER_G, EpisodeParams, PumpParams

PUMP_ON_THRESH = 0.05  # nominal g/s; below this the pump counts as stopped (drip trigger)


class Plant:
    def __init__(self, p: EpisodeParams, dt_sub: float = 0.05, total_water: float = TOTAL_WATER_G,
                 pump: PumpParams | None = None):
        self.p = p
        self.dt = dt_sub
        self.total_water = total_water
        self.pump = pump or PumpParams(1.0, 0.0, 90.0, -1.0, 0.0)
        self.M_res0 = total_water + self.pump.res_margin   # finite reservoir (g)
        self.R_eq = p.R0 * (1.0 + p.R_eq_frac)
        self.R_max = p.R0 * p.R_max_frac
        self.reset()

    def reset(self) -> None:
        self.t = 0.0
        self.S = 0.0           # step-counted mass, nominal units (what the controller can count)
        self.M_in_true = 0.0   # mass actually pumped out of the reservoir
        self.M_out = 0.0
        self.M_abs = 0.0
        self.m_free = 0.0
        self.v_line = 0.0
        self.m_drip = 0.0
        self.R = self.p.R0
        self.q_pump = 0.0      # true pump output this substep (g/s)
        self.q_in = 0.0        # g/s arriving at the cone
        self.q_out = 0.0
        self._prev_on = False
        self._event_fired = False

    def pump_gain(self) -> float:
        k = self.pump
        g = k.gain * (1.0 + k.drift * (1.0 - np.exp(-self.t / k.tau_drift)))
        if k.slip_t >= 0.0 and self.t >= k.slip_t:
            g *= 1.0 - k.slip_frac
        return float(g)

    @property
    def h(self) -> float:
        p = self.p
        return p.h_ref_cm * (max(self.m_free, 0.0) / p.m_ref_g) ** p.gamma

    def trigger_event(self, J: float = 2.5) -> None:
        """Manually inject a fines slug (sudden resistance jump). Viewer / testing only."""
        self.R = float(min(self.R * J, self.R_max))

    def balance_residual(self) -> float:
        return self.M_in_true - (self.M_out + self.M_abs + self.m_free + self.v_line + self.m_drip)

    def substep(self, s_req: float) -> None:
        p, dt = self.p, self.dt
        # 1. pump -> line buffer. Controller counts s; the pump delivers gain * s.
        s = max(0.0, s_req)
        g = self.pump_gain()
        dm = min(g * s * dt, max(0.0, self.M_res0 - self.M_in_true))   # reservoir runs dry
        self.q_pump = dm / dt
        self.S += s * dt                                               # step counter keeps counting
        self.M_in_true += dm
        self.v_line += dm
        on = s > PUMP_ON_THRESH
        # 2. on->off: part of the line buffer becomes post-stop drip (transfer, conserved)
        if self._prev_on and not on:
            tr = p.drip_frac * self.v_line
            self.v_line -= tr
            self.m_drip += tr
        self._prev_on = on
        # 3. line and drip deliver to the cone
        d_line = min(self.v_line, self.v_line / p.tau_line * dt)
        d_drip = min(self.m_drip, self.m_drip / p.tau_drip * dt)
        self.v_line -= d_line
        self.m_drip -= d_drip
        inflow = d_line + d_drip
        self.q_in = inflow / dt
        self.m_free += inflow
        # 4. absorption (taken from free water, capped)
        a = max(0.0, min(p.alpha_abs * inflow, p.m_ret_max - self.M_abs, self.m_free))
        self.M_abs += a
        self.m_free -= a
        # 5. drainage; cap uses water available this substep (inflow included)
        out = min(self.h / self.R * dt, self.m_free)
        self.q_out = out / dt
        self.m_free -= out
        self.M_out += out
        # 6. bed resistance: volume + head*pour + agitation build-up, relaxation during pauses
        pf = min(1.0, self.q_in / 3.0)
        dR = (
            p.kappa_c * self.q_in
            + p.kappa_h * pf * self.h
            + p.kappa_q * self.q_in * self.q_in
            - p.lam_relax * (1.0 - pf) * max(0.0, self.R - self.R_eq)
        ) * dt
        self.R = float(np.clip(self.R + dR, p.R0, self.R_max))
        if (not self._event_fired and p.event_t >= 0.0 and self.t >= p.event_t
                and self.m_free > 1.0):                      # fines slug: sudden resistance jump
            self.R = float(min(self.R * p.event_J, self.R_max))
            self._event_fired = True
        self.t += dt
