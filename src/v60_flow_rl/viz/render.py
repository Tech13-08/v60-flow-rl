"""pygame renderer: reservoir -> V60 cone (pool + bed) -> carafe, HUD, strip chart, help overlay."""
from __future__ import annotations

import pygame

from ..env import OBS_IDX
from ..plant import CLOG_NAMES

W, H = 960, 600
CX, TOP_Y, BOT_Y, HW_TOP, HW_BOT = 300, 140, 300, 100, 10
BED_TOP_Y = 268
BG, PANEL, INK, DIM = (24, 26, 32), (34, 37, 46), (225, 228, 235), (130, 136, 150)
WATER, COFFEE = (70, 140, 220), (196, 150, 98)
SERIES = [
    ("target", (240, 240, 120)), ("motor", (255, 150, 255)), ("pump out", (90, 170, 255)),
    ("into cone", (80, 220, 220)), ("drain", (120, 220, 140)), ("excess", (255, 170, 80)),
    ("R/R0", (230, 100, 100)),
]


def _hw(y: float) -> float:
    return HW_BOT + (HW_TOP - HW_BOT) * (BOT_Y - y) / (BOT_Y - TOP_Y)


def _clamp(v: float) -> float:
    return max(0.0, min(1.0, float(v)))


class Renderer:
    def __init__(self) -> None:
        pygame.init()
        pygame.font.init()
        self.surf = pygame.display.set_mode((W, H))
        pygame.display.set_caption("v60-flow-rl")
        self.font = pygame.font.SysFont("monospace", 14)
        self.small = pygame.font.SysFont("monospace", 12)
        self.big = pygame.font.SysFont("monospace", 18, bold=True)
        self.hist: list[tuple] = []
        self.help_on = False

    def reset(self) -> None:
        self.hist = []

    def text(self, s, x, y, color=INK, font=None):
        self.surf.blit((font or self.font).render(s, True, color), (x, y))

    def update(self, env, obs, info, record: bool = True, status: str = "") -> None:
        pl, c = env.plant, env.cfg
        qm = c.q_max
        if record:
            self.hist.append((
                _clamp(info["q_target"] / qm), _clamp(info["q_motor"] / qm), _clamp(info["q_pump"] / qm),
                _clamp(info["q_in"] / qm), _clamp(info["q_out"] / qm),
                _clamp(obs[OBS_IDX["excess"]] / 1.5), _clamp((info["R_ratio"] - 1.0) / 7.0),
            ))
        s = self.surf
        s.fill(BG)
        # reservoir -> tube -> cone
        pygame.draw.rect(s, PANEL, (40, 200, 90, 140), border_radius=6)
        lvl = _clamp((pl.M_res0 - pl.M_in_true) / pl.M_res0)
        pygame.draw.rect(s, WATER, (42, 338 - 136 * lvl, 86, 136 * lvl))
        self.text("reservoir", 48, 346, DIM)
        pygame.draw.lines(s, DIM, False, [(130, 215), (160, 215), (160, 95), (CX, 95)], 3)
        cone = [(CX - HW_TOP, TOP_Y), (CX + HW_TOP, TOP_Y), (CX + HW_BOT, BOT_Y), (CX - HW_BOT, BOT_Y)]
        pygame.draw.polygon(s, PANEL, cone)
        frac = _clamp(pl.m_free / c.m_free_overflow)
        y_l = BED_TOP_Y - frac * (BED_TOP_Y - TOP_Y - 10)
        if pl.m_free > 0.3:
            pygame.draw.polygon(s, WATER, [(CX - _hw(y_l), y_l), (CX + _hw(y_l), y_l),
                                           (CX + _hw(BED_TOP_Y), BED_TOP_Y), (CX - _hw(BED_TOP_Y), BED_TOP_Y)])
        k = _clamp((info["R_ratio"] - 1.0) / 3.0)
        bed_col = tuple(int(COFFEE[i] * (1 - 0.65 * k)) for i in range(3))
        pygame.draw.polygon(s, bed_col, [(CX - _hw(BED_TOP_Y), BED_TOP_Y), (CX + _hw(BED_TOP_Y), BED_TOP_Y),
                                         (CX + HW_BOT, BOT_Y), (CX - HW_BOT, BOT_Y)])
        pygame.draw.polygon(s, DIM, cone, 2)
        if info["q_in"] > 0.05:
            pygame.draw.line(s, WATER, (CX, 95), (CX, y_l if pl.m_free > 0.3 else BED_TOP_Y),
                             max(1, int(1 + info["q_in"] * 1.2)))
        if pl.q_out > 0.05:
            pygame.draw.line(s, WATER, (CX, BOT_Y), (CX, 520 - 130 * _clamp(pl.M_out / 250.0)), max(1, int(1 + pl.q_out)))
        pygame.draw.rect(s, PANEL, (CX - 60, 380, 120, 140), border_radius=6)
        f_out = _clamp(pl.M_out / 250.0)
        pygame.draw.rect(s, (110, 70, 40), (CX - 58, 518 - 136 * f_out, 116, 136 * f_out))
        self.text("carafe", CX - 22, 526, DIM)
        # HUD
        x = 620
        name = CLOG_NAMES.get(info["clog_mode"], "?")
        self.text(f"t = {pl.t:5.0f} s / {c.t_max:.0f}", x, 12, font=self.big)
        self.text(f"grind {info['grind_um']:.0f} um   clog: {name}   pump ctrl: {info['flow_ctrl']}", x, 36, DIM)
        rows = [
            ("poured est / true", f"{info['M_in_est']:5.1f}/{info['M_in_true']:5.1f} g"),
            ("scale poured (meas)", f"{info['M_scale']:6.1f} g"),
            ("reservoir left", f"{info['M_res_left']:6.1f} g"),
            ("in carafe (true)", f"{pl.M_out:6.1f} g"),
            ("water in cone (true)", f"{pl.m_free:6.1f} g"),
            ("unaccounted (scale)", f"{obs[OBS_IDX['hold']] * 100:6.1f} g"),
            ("excess > allowance", f"{obs[OBS_IDX['excess']] * 100:6.1f} g"),
            ("target flow", f"{info['q_target']:6.2f} g/s"),
            ("motor cmd (nominal)", f"{info['q_motor']:6.2f} g/s"),
            ("pump out (true)", f"{info['q_pump']:6.2f} g/s"),
            ("flow into cone", f"{info['q_in']:6.2f} g/s"),
            ("drain rate (true)", f"{info['q_out']:6.2f} g/s"),
            ("pump gain true/est", f"{info['pump_gain']:5.3f}/{info['g_hat']:5.3f}"),
            ("bed clog R/R0 (hid)", f"{info['R_ratio']:6.2f}"),
            ("guard trips", f"{info['guard_trips']:6d}"),
        ]
        for i, (lab, val) in enumerate(rows):
            self.text(lab, x, 60 + 16 * i, DIM)
            self.text(val, x + 172, 60 + 16 * i)
        if env.guard.inhibit:
            self.text(f"GUARD INHIBIT (hold {env.guard.hold_rem:.0f}s)", x, 304, (255, 90, 90), self.big)
        elif obs[OBS_IDX["in_rest"]] > 0.5:
            self.text("BLOOM REST", x, 304, (255, 200, 90), self.big)
        elif env.lockout > 0:
            self.text(f"restart lockout {env.lockout:.1f}s", x, 304, (255, 200, 90), self.big)
        if info["outcome"]:
            ok = info["outcome"] == "success"
            self.text(info["outcome"].upper(), x, 326, (120, 230, 140) if ok else (255, 90, 90), self.big)
        self._chart((x, 358, 320, 140))
        if status:
            self.text(status, 20, 560, INK)
            self.text("space pause|right step|up/dn speed|R reset|N seed|Tab policy|[ ] grind|M clog|0 rand|"
                      "X slug|T ctrl|G gain|V res|H help|Esc", 20, 580, DIM, self.small)
        if self.help_on:
            self._help(env)
        pygame.display.flip()

    def _chart(self, rect) -> None:
        x0, y0, w, h = rect
        pygame.draw.rect(self.surf, PANEL, rect)
        for j, (name, col) in enumerate(SERIES):
            self.text(name, x0 + 4 + 106 * (j % 3), y0 + h + 4 + 15 * (j // 3), col, self.small)
            if len(self.hist) > 1:
                pts = [(x0 + k / 300.0 * w, y0 + h - row[j] * h) for k, row in enumerate(self.hist)]
                pygame.draw.lines(self.surf, col, False, pts, 2)
        pygame.draw.rect(self.surf, DIM, rect, 1)

    def _help(self, env) -> None:
        g = env.gcfg
        lines = [
            "HELP (H to close)", "",
            "poured est.   controller's belief: step count x estimated pump gain",
            "poured true   mass that actually left the reservoir (hidden)",
            "unaccounted   poured minus carafe from noisy scale readings (includes absorbed water)",
            "excess        unaccounted minus expected absorption; guard and PI watch this",
            "target flow   what the policy asks for (g/s)",
            "motor cmd     step rate the controller sends, in g/s at nominal gain (feedforward x trim)",
            "pump out      what the pump really delivers = gain x motor cmd (gain error, drift, slip hidden)",
            "flow into cone pump out delayed by the tube, plus post-stop drip",
            "drain rate    water leaving the bed into the carafe",
            "bed clog      resistance vs start: 1 = clean (hidden); darker bed = more clogged",
            "pump gain     true vs the controller's estimate; trim = cumulative-mass correction multiplier",
            "pump ctrl     none = feedforward only | trim | adapt (gain estimate) | full",
            "scale cap     pour stops when max(step estimate, scale reading) hits the target: bounds over-delivery",
            "FAULT         step estimate vs scale differ > 15% (or 6 g) for 3 s -> abort (dry reservoir, big gain error)",
            "",
            f"guard: stops pump if excess > {g.h_trip:.0f} g, or > {g.h_stall:.0f} g while draining < {g.q_stall} g/s;",
            f"       holds >= {g.t_hold:.0f} s, clears < {g.h_clear:.0f} g, aborts after {g.abort_window:.0f} s without recovery.",
            "bloom: first 50 g, then the pump waits until t = 45 s.",
        ]
        ov = pygame.Surface((W - 40, 20 * len(lines) + 20), pygame.SRCALPHA)
        ov.fill((18, 20, 26, 238))
        self.surf.blit(ov, (20, 30))
        for i, ln in enumerate(lines):
            self.text(ln, 34, 40 + 20 * i, INK if i else (255, 200, 90))

    def save(self, path: str) -> None:
        pygame.image.save(self.surf, path)
