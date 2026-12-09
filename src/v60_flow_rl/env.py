"""Gymnasium env: 1 Hz flow-rate action q_ref (g/s), 20 Hz plant substeps, measured-only observations.
Chain: q_ref -> guard/bloom/lockout gating -> PumpController (feedforward + cumulative trim)
       -> motor command s (nominal g/s) -> pump with hidden gain/drift/slip -> line buffer -> cone."""
from __future__ import annotations

from dataclasses import asdict

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from .config import EnvConfig, RewardConfig
from .control import Guard, GuardConfig, PumpController, PumpCtrlConfig
from .plant import Plant, sample_params, sample_pump
from .plant.sensors import Sensors

OBS_NAMES = [
    "t", "M_in_step", "in_hat", "cup_hat", "hold", "excess", "q_out_hat", "flow_mean",
    "prev_q_ref", "in_rest", "rest_remaining", "ms_idx", "ms_remaining", "eff_on",
    "lockout", "guard_inhibit", "guard_hold_rem", "since_trip",
]
OBS_IDX = {n: i for i, n in enumerate(OBS_NAMES)}
OBS_DIM = len(OBS_NAMES)


class FlowBrewEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(
        self,
        cfg: EnvConfig | None = None,
        guard_cfg: GuardConfig | None = None,
        reward_cfg: RewardConfig | None = None,
        pump_cfg: PumpCtrlConfig | None = None,
        grind_um: float | None = None,     # None -> sampled per episode
        clog_mode: str = "mixed",
        rand_scale: float = 1.0,           # 0 -> deterministic nominal bed/sensor hidden state
        pump_rand: float | None = None,    # None -> follows rand_scale
        pump_gain: float | None = None,    # force the pump's t=0 gain (e.g. 0.9)
        res_margin: float | None = None,   # reservoir margin above 250 g (g); negative = runs dry
        flow_ctrl: str = "full",           # none | trim | adapt | full
    ):
        super().__init__()
        self.cfg = cfg or EnvConfig()
        self.gcfg = guard_cfg or GuardConfig()
        self.rcfg = reward_cfg or RewardConfig()
        self.pcfg = pump_cfg or PumpCtrlConfig()
        self.default_grind, self.default_mode, self.rand_scale = grind_um, clog_mode, rand_scale
        self.pump_rand, self.pump_gain, self.default_ctrl = pump_rand, pump_gain, flow_ctrl
        self.res_margin = res_margin
        c, r = self.cfg, self.rcfg
        self.n_sub = int(round(c.dt_policy / c.dt_sub))
        self.sample_every = int(round(c.sample_dt / c.dt_sub))
        self.N = int(round(c.t_max / c.dt_policy))
        self.action_space = spaces.Box(0.0, c.q_max, (1,), np.float32)
        self.observation_space = spaces.Box(-np.inf, np.inf, (OBS_DIM,), np.float32)
        t = np.arange(1, self.N + 1) * c.dt_policy
        per = r.w_time * c.dt_policy + r.w_ramp * np.maximum(0.0, t - r.ramp_start) ** 2
        self._rem = np.cumsum(per[::-1])[::-1]   # _rem[k-1] = sum_{j=k}^{N} per-step time cost
        self._pen_max = (r.w_guard + 2 * r.w_switch + r.w_smooth * c.q_max
                         + r.w_holdup * c.total_water + r.w_clog * r.clog_norm_max)

    # ---------------------------------------------------------------- helpers
    def _in_rest(self) -> bool:
        return (not self.bloom_done) and self.M_deliv >= self.cfg.bloom_g - 1e-6

    def _refresh_features(self) -> None:
        s = self.sensors
        self.in_hat = s.mean_last(s.in_hist, 1.0)
        self.cup_hat = s.mean_last(s.cup_hist, 1.0)
        self.hold = self.in_hat - self.cup_hat
        self.excess = max(0.0, self.hold - self.guard.allowance(self.in_hat))
        self.q_out_hat = s.out_rate(5.0)
        self.M_scale = s.mean_last(s.in_hist, 0.5)      # reservoir scale, short window (less lag)
        self.M_deliv = max(self.M_deliv, self.M_scale)  # delivered-mass belief, never decreases

    def _complete(self) -> bool:
        c = self.cfg
        if self.t_pour_done is None or self.plant.t - self.t_pour_done < c.done_dwell:
            return False
        wr = self.sensors.window_rate(c.done_window, 1.0)
        if wr is None or wr >= c.done_rate:
            return False
        return c.ret_band[0] <= self.hold <= c.ret_band[1]

    def _obs(self) -> np.ndarray:
        c, g, pl = self.cfg, self.guard, self.plant
        idx = min(int(self.M_deliv // c.bloom_g + 1e-9), 5)
        rest = self._in_rest()
        o = [
            pl.t / c.t_max,
            self.M_deliv / c.total_water,
            self.in_hat / c.total_water,
            self.cup_hat / c.total_water,
            self.hold / 100.0,
            self.excess / 100.0,
            self.q_out_hat / c.q_max,
            self.flow_mean / c.q_max,
            self.prev_q_ref / c.q_max,
            float(rest),
            max(0.0, c.bloom_end_t - pl.t) / c.bloom_end_t if rest else 0.0,
            idx / 5.0,
            (0.0 if idx >= 5 else ((idx + 1) * c.bloom_g - self.M_deliv)) / c.bloom_g,
            float(self.prev_eff_on),
            self.lockout / c.t_off_min,
            float(g.inhibit),
            g.hold_rem / self.gcfg.t_hold,
            min(g.since_trip, 60.0) / 60.0,
        ]
        return np.asarray(o, dtype=np.float32)

    def _info(self, outcome: str | None) -> dict:
        pl = self.plant
        return {
            "t": pl.t, "outcome": outcome, "grind_um": self.params.grind_um,
            "clog_mode": self.params.clog_mode, "flow_ctrl": self.flow_ctrl,
            # flow chain (g/s, mean over the last policy step)
            "q_target": self.q_target, "q_gated": self.flow_mean, "q_motor": self.q_motor,
            "q_pump": self.q_pump, "q_in": self.q_in_mean, "q_out": self.q_out_mean,
            # controller belief vs truth
            "M_in_est": self.M_est, "M_in_true": pl.M_in_true, "S_steps": pl.S,
            "M_deliv": self.M_deliv, "M_scale": self.M_scale, "M_res_left": pl.M_res0 - pl.M_in_true,
            "reservoir_dry": pl.M_in_true >= pl.M_res0 - 1e-9, "div_n": self.div_n,
            "g_hat": self.pump.g_hat, "trim_m": self.pump.m, "pump_gain": pl.pump_gain(),
            # privileged / diagnostics (never put these in the policy observation)
            "R_ratio": pl.R / pl.p.R0, "m_free": pl.m_free, "M_abs": pl.M_abs,
            "M_out_true": pl.M_out, "v_line": pl.v_line, "m_drip": pl.m_drip,
            "balance_residual": pl.balance_residual(),
            "guard_trips": self.guard.trips, "pump_toggles": self.toggles_total,
            "peak_excess": self.peak_excess,
            "params": asdict(self.params), "pump_params": asdict(self.pump_params),
        }

    # ---------------------------------------------------------------- gym API
    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        o = options or {}
        rs = o.get("rand_scale", self.rand_scale)
        pr = o.get("pump_rand", self.pump_rand)
        pr = rs if pr is None else pr
        self.flow_ctrl = o.get("flow_ctrl", self.default_ctrl)
        self.params = sample_params(
            self.np_random, o.get("grind_um", self.default_grind),
            o.get("clog_mode", self.default_mode), rs,
        )
        self.sensors = Sensors(self.np_random, self.cfg.sample_dt, rs)
        self.pump_params = sample_pump(self.np_random, pr, o.get("pump_gain", self.pump_gain),
                                       o.get("res_margin", self.res_margin))
        self.plant = Plant(self.params, self.cfg.dt_sub, self.cfg.total_water, self.pump_params)
        self.pump = PumpController(self.cfg.sample_dt, self.flow_ctrl, self.pcfg)
        self.guard = Guard(self.gcfg)
        self.k = 0
        self.bloom_done = False
        self.M_est = 0.0               # controller's calibrated delivered-mass estimate (g_hat * steps)
        self.M_deliv = 0.0             # running max(step estimate, scale reading): milestones and caps
        self.M_scale = 0.0
        self.div_n = 0
        self.prev_q_ref = 0.0
        self.lockout = 0.0
        self.prev_eff_on = False
        self.flow_mean = 0.0
        self.t_pour_done: float | None = None
        self.toggles_total = 0
        self.peak_excess = 0.0
        self.sub_count = 0
        self.q_target = self.q_motor = self.q_pump = self.q_in_mean = self.q_out_mean = 0.0
        self.sensors.sample(0.0, 0.0, 0.0)
        self.pump.on_sample()
        self._refresh_features()
        return self._obs(), self._info(None)

    def step(self, action):
        c, r, pl = self.cfg, self.rcfg, self.plant
        q_ref = float(np.clip(np.asarray(action, dtype=np.float64).reshape(-1)[0], 0.0, c.q_max))
        if self._in_rest():                      # bloom rest: policy action masked
            q_user, dq = 0.0, 0.0
        else:
            q_user, dq = q_ref, abs(q_ref - self.prev_q_ref)
            self.prev_q_ref = q_ref
        tripped, toggles = 0, 0
        flow_acc = qm_acc = qp_acc = qin_acc = qout_acc = 0.0
        for _ in range(self.n_sub):
            if (not self.bloom_done and self.M_deliv >= c.bloom_g - 1e-6
                    and pl.t >= c.bloom_end_t - 1e-9):
                self.bloom_done = True
            cap = c.total_water if self.bloom_done else c.bloom_g
            allowed = q_user > c.pump_on_thresh and not self.guard.inhibit and self.lockout <= 1e-9
            q_t = q_user if allowed else 0.0
            s = self.pump.command(q_t)           # feedforward (/g_hat) * trim
            s = min(s, max(0.0, cap - self.M_deliv) / (self.pump.g_hat * c.dt_sub))   # dual-source cap
            q_eff = s * self.pump.g_hat / self.pump.m if s > 0.0 else 0.0           # gated target flow
            eff_on = s > c.pump_on_thresh
            if self.prev_eff_on and not eff_on:
                self.lockout = c.t_off_min
            if eff_on != self.prev_eff_on:
                toggles += 1
            if not eff_on and self.lockout > 0.0:
                self.lockout = max(0.0, self.lockout - c.dt_sub)
            self.prev_eff_on = eff_on
            pl.substep(s)
            dS = s * c.dt_sub
            self.M_est += self.pump.g_hat * dS
            self.M_deliv = max(self.M_deliv, self.M_est)
            self.pump.accumulate(q_eff * c.dt_sub, dS)
            flow_acc += q_eff
            qm_acc += s
            qp_acc += pl.q_pump
            qin_acc += pl.q_in
            qout_acc += pl.q_out
            self.sub_count += 1
            if self.sub_count % self.sample_every == 0:
                self.sensors.sample(pl.t, pl.M_in_true, pl.M_out)
                self.pump.on_sample()
                self._refresh_features()
            if self.guard.update(c.dt_sub, self.excess, self.q_out_hat):
                tripped = 1
        self.pump.tick(self.sensors.in_hist)
        big = max(self.M_est, self.M_scale)
        gap = abs(self.M_est - self.M_scale)
        if big > c.div_min_mass and gap > max(c.div_abs, c.div_frac * big):
            self.div_n += 1
        else:
            self.div_n = 0
        fault = self.div_n >= c.div_ticks      # step count and scale disagree (dry reservoir, bad gain)
        self.k += 1
        t = pl.t
        n = self.n_sub
        self.flow_mean, self.q_motor, self.q_pump = flow_acc / n, qm_acc / n, qp_acc / n
        self.q_in_mean, self.q_out_mean = qin_acc / n, qout_acc / n
        self.q_target = q_ref
        self.toggles_total += toggles
        self.peak_excess = max(self.peak_excess, self.excess)
        if self.t_pour_done is None and self.M_deliv >= c.total_water - 1e-6:
            self.t_pour_done = t

        reward = (
            -r.w_time * c.dt_policy
            - r.w_ramp * max(0.0, t - r.ramp_start) ** 2
            - r.w_guard * tripped - r.w_switch * toggles - r.w_smooth * dq
            - r.w_holdup * self.excess
            - r.w_clog * (pl.R - pl.p.R0) / pl.p.R0
        )
        outcome = None
        abort = self.guard.policy_tick(self.excess)
        overflow = pl.m_free > c.m_free_overflow
        if abort or overflow or fault:
            outcome = "abort_fault" if fault else ("abort_guard" if abort else "abort_overflow")
            n_rem = self.N - self.k + 1
            reward = -(r.R_timeout + self._rem[self.k - 1] + n_rem * self._pen_max + r.abort_margin)
        elif self._complete():
                        outcome, reward = "success", reward + r.R_done - r.wpooplarly * max(0.0, r.tpoopearly - t)
        elif self.k >= self.N:
            outcome, reward = "timeout", reward - r.R_timeout
        return self._obs(), float(reward), outcome is not None, False, self._info(outcome)
