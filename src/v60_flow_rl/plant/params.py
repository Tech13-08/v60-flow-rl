"""Episode parameters: grind sets the nominal bed; the rest is randomized hidden state."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

DOSE_G = 15.0
TOTAL_WATER_G = 250.0
D_REF_UM = 700.0           # reference grind (microns)
R0_REF = 1.5               # cm*s/g at D_REF_UM  (~2 g/s drain at 3 cm head)
GRIND_RANGE_UM = (400.0, 1000.0)
CLOG_MODES = {"mixed": 0, "volume": 1, "head": 2, "no_recovery": 3, "agitation": 4, "none": 5, "events": 6}

CLOG_NAMES = {v: k for k, v in CLOG_MODES.items()}


@dataclass(frozen=True)
class EpisodeParams:
    grind_um: float
    clog_mode: int
    R0: float          # initial bed resistance, cm*s/g
    R_eq_frac: float   # relaxation floor above R0 (fraction of R0)
    R_max_frac: float  # R ceiling (multiple of R0)
    kappa_c: float     # R growth per gram through bed
    kappa_h: float     # R growth per (cm of head * s) while pouring
    kappa_q: float     # R growth per (g/s)^2 * s of inflow (fines migration / agitation)
    lam_relax: float   # 1/s, recovery rate during pauses
    gamma: float       # head exponent
    h_ref_cm: float    # head at m_ref_g free water
    m_ref_g: float
    alpha_abs: float   # fraction of inflow absorbed until cap
    m_ret_max: float   # grounds + paper retention cap, g
    tau_line: float    # s, line transit time constant
    drip_frac: float   # fraction of line buffer that becomes post-stop drip
    tau_drip: float    # s
    event_t: float     # s, fines-slug event time (<0 = none)
    event_J: float     # resistance multiplier at the event


def _lognormal(rng: np.random.Generator, sigma: float, scale: float) -> float:
    return float(np.exp(scale * sigma * rng.standard_normal()))


def sample_params(
    rng: np.random.Generator,
    grind_um: float | None = None,
    clog_mode: str = "mixed",
    rand_scale: float = 1.0,
) -> EpisodeParams:
    """grind_um=None samples uniformly from GRIND_RANGE_UM. rand_scale=0 -> nominal values."""
    if grind_um is None:
        grind_um = float(rng.uniform(*GRIND_RANGE_UM))
    s = rand_scale
    R0 = R0_REF * (D_REF_UM / grind_um) ** 2 * _lognormal(rng, 0.15, s)  # Kozeny-Carman trend

    clog_gain = 0.5 * _lognormal(rng, 0.4, s)    # fraction of R0 added over 250 g
    head_gain = 0.3 * _lognormal(rng, 0.4, s)    # fraction of R0 added over 180 cm*s
    kappa_c = clog_gain * R0 / TOTAL_WATER_G
    kappa_h = head_gain * R0 / 180.0
    kappa_q = 0.4 * _lognormal(rng, 0.4, s) * R0 / 1000.0   # ~0.4*R0 at 4 g/s over 250 g
    lam = (1.0 / 40.0) * _lognormal(rng, 0.4, s)
    mode = CLOG_MODES[clog_mode]
    if mode == CLOG_MODES["volume"]:
        kappa_h, lam, kappa_q = 0.0, 0.0, 0.0
    elif mode == CLOG_MODES["head"]:
        kappa_c *= 0.1
    elif mode == CLOG_MODES["no_recovery"]:
        lam = 0.0
    elif mode == CLOG_MODES["agitation"]:
        kappa_c *= 0.2
        kappa_h *= 0.2
        kappa_q *= 2.5
    elif mode == CLOG_MODES["none"]:
        kappa_c = kappa_h = kappa_q = 0.0
    elif mode == CLOG_MODES["events"]:
        kappa_c *= 0.5
        kappa_h *= 0.5
        kappa_q *= 0.5

    u_ev = float(rng.random())
    t_ev = float(rng.uniform(20.0, 140.0))
    j_ev = float(rng.uniform(1.8, 3.0))
    if mode == CLOG_MODES["events"]:
        has_event = (u_ev < 0.85) if s > 0 else True
    else:
        has_event = bool(s > 0 and u_ev < 0.25 and mode == CLOG_MODES["mixed"])
    if s == 0:
        t_ev, j_ev = 60.0, 2.2
    event_t = t_ev if has_event else -1.0

    gamma = float(np.clip(1.0 / 3.0 + s * rng.uniform(0.0, 0.67) * 0.5, 0.33, 1.0))
    return EpisodeParams(
        grind_um=grind_um,
        clog_mode=mode,
        R0=R0,
        R_eq_frac=0.15 * _lognormal(rng, 0.3, s),
        R_max_frac=8.0,
        kappa_c=kappa_c,
        kappa_h=kappa_h,
        kappa_q=kappa_q,
        event_t=event_t,
        event_J=j_ev,
        lam_relax=lam,
        gamma=gamma,
        h_ref_cm=8.0,
        m_ref_g=200.0,
        alpha_abs=float(np.clip(0.7 * _lognormal(rng, 0.12, s), 0.4, 0.95)),
        m_ret_max=float((2.0 * DOSE_G + 4.0) * _lognormal(rng, 0.10, s)),
        tau_line=float(0.5 * _lognormal(rng, 0.25, s)),
        drip_frac=float(np.clip(0.03 * _lognormal(rng, 0.4, s), 0.0, 0.2)),
        tau_drip=float(2.0 * _lognormal(rng, 0.3, s)),
    )


@dataclass(frozen=True)
class PumpParams:
    gain: float        # true delivered mass per nominal (step-counted) mass at t=0
    drift: float       # fractional gain change reached after ~tau_drift (tube warming / wear)
    tau_drift: float   # s
    slip_t: float      # s, sudden gain drop (<0 = none)
    slip_frac: float
    res_margin: float = 30.0  # g of water in the reservoir above the 250 g recipe total


def sample_pump(rng: np.random.Generator, rand_scale: float = 1.0, gain: float | None = None,
                res_margin: float | None = None) -> PumpParams:
    """Hidden pump variance. rand_scale=0 -> gain 1, no drift, no slip. gain= forces the t=0 gain."""
    s = rand_scale
    z = float(rng.standard_normal())
    drift = float(rng.uniform(-0.06, 0.03))
    tau = float(rng.uniform(60.0, 120.0))
    u = float(rng.random())
    t_sl = float(rng.uniform(40.0, 200.0))
    frac = float(rng.uniform(0.03, 0.08))
    z2 = float(rng.standard_normal())
    g0 = float(gain) if gain is not None else float(np.exp(0.04 * s * z))
    has_slip = s > 0 and u < 0.3
    margin = float(res_margin) if res_margin is not None else float(30.0 * np.exp(0.3 * s * z2))
    return PumpParams(g0, s * drift, tau, t_sl if has_slip else -1.0, frac, margin)
