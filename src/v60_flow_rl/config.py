from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class EnvConfig:
    dt_policy: float = 1.0
    dt_sub: float = 0.05
    t_max: float = 300.0
    q_max: float = 6.0
    total_water: float = 250.0
    bloom_g: float = 50.0
    bloom_end_t: float = 45.0        # bloom timed from t=0
    t_off_min: float = 2.0           # restart lockout after any effective stop
    pump_on_thresh: float = 0.05     # g/s
    sample_dt: float = 0.1           # 10 Hz scale sampling
    m_free_overflow: float = 180.0   # true pool overflow -> fault
    done_dwell: float = 10.0
    done_window: float = 10.0
    done_rate: float = 0.03          # g/s, window-mean carafe change
    ret_band: tuple[float, float] = (22.0, 48.0)  # accepted unaccounted-mass band at completion
    div_abs: float = 6.0             # step-vs-scale fault: minimum gap (g)
    div_frac: float = 0.15           # ...or this fraction of delivered mass, whichever is larger
    div_ticks: int = 3               # consecutive 1 s ticks over threshold -> fault
    div_min_mass: float = 15.0       # only checked once this much has been delivered


@dataclass(frozen=True)
class RewardConfig:
    w_time: float = 0.01
    w_ramp: float = 1e-4
    ramp_start: float = 180.0
    w_guard: float = 1.0
    w_switch: float = 0.2            # per effective pump on/off toggle
    w_smooth: float = 0.02           # per g/s change in q_ref
    w_holdup: float = 0.002
    w_clog: float = 0.02
    clog_norm_max: float = 7.0       # max (R-R0)/R0 given R_max_frac=8
    R_done: float = 20.0
    tpoopearly: float = 180.0            
    wpooplarly: float = 0.3
    R_timeout: float = 50.0
    abort_margin: float = 10.0
