"""Watch episodes. Live window with controls; --save runs headless and writes PNGs."""
import argparse
import os

ap = argparse.ArgumentParser()
ap.add_argument("--policy", default="pi60", help="pi30 | pi60 | const:<g/s>")
ap.add_argument("--grind", type=float, default=550.0)
ap.add_argument("--mode", default="events")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--rand", type=float, default=1.0)
ap.add_argument("--ctrl", default="full", help="none | trim | adapt | full")
ap.add_argument("--gain", type=float, default=None, help="force pump gain, e.g. 0.9")
ap.add_argument("--margin", type=float, default=None, help="reservoir margin above 250 g; negative runs dry")
ap.add_argument("--speed", type=float, default=2.0, help="sim-seconds per wall-second (1 = real time)")
ap.add_argument("--save", default=None, help="headless: write <save>_mid.png and <save>_end.png")
a = ap.parse_args()
if a.save:
    os.environ["SDL_VIDEODRIVER"] = "dummy"

import pygame  # noqa: E402

from v60_flow_rl import FlowBrewEnv  # noqa: E402
from v60_flow_rl.baselines import ConstantFlow, PIBaseline  # noqa: E402
from v60_flow_rl.plant import CLOG_MODES  # noqa: E402
from v60_flow_rl.viz import Renderer  # noqa: E402

POLS = ["pi60", "pi30", "const:5.0", "const:2.5"]
SPEEDS = [0.5, 1, 2, 5, 10, 20, 50]
MODES = list(CLOG_MODES)
CTRLS = ["none", "trim", "adapt", "full"]
GAINS = [None, 0.90, 0.95, 1.05, 1.10]
MARGINS = [None, 15.0, 0.0, -60.0]


def make_policy(name):
    if name.startswith("const:"):
        return ConstantFlow(float(name.split(":")[1]))
    return PIBaseline(target=30.0 if name == "pi30" else 60.0)


if a.policy not in POLS:
    POLS.insert(0, a.policy)
if a.gain is not None and a.gain not in GAINS:
    GAINS.append(a.gain)
if a.margin is not None and a.margin not in MARGINS:
    MARGINS.append(a.margin)
pol_i = POLS.index(a.policy)
speed_i = min(range(len(SPEEDS)), key=lambda i: abs(SPEEDS[i] - a.speed))
mode_i, ctrl_i, gain_i = MODES.index(a.mode), CTRLS.index(a.ctrl), GAINS.index(a.gain)
marg_i = MARGINS.index(a.margin)
seed, paused, grind, rand = a.seed, False, a.grind, a.rand

env = FlowBrewEnv()
rd = Renderer()
pol, obs, info, done = None, None, None, False


def status():
    st = "PAUSED" if paused else f"{SPEEDS[speed_i]}x"
    end = f"  [{info['outcome']}]" if done else ""
    gn = "-" if GAINS[gain_i] is None else f"{GAINS[gain_i]:.2f}"
    rm = "-" if MARGINS[marg_i] is None else f"{MARGINS[marg_i]:.0f}g"
    return (f"{st} | {POLS[pol_i]} | seed {seed} | grind {grind:.0f} | {MODES[mode_i]} | "
            f"rand {'on' if rand > 0 else 'off'} | pump {CTRLS[ctrl_i]} gain {gn} res {rm}{end}")


def restart():
    global pol, obs, info, done
    pol = make_policy(POLS[pol_i])
    opts = {"grind_um": grind, "clog_mode": MODES[mode_i], "rand_scale": rand, "flow_ctrl": CTRLS[ctrl_i]}
    if GAINS[gain_i] is not None:
        opts["pump_gain"] = GAINS[gain_i]
    if MARGINS[marg_i] is not None:
        opts["res_margin"] = MARGINS[marg_i]
    obs, info = env.reset(seed=seed, options=opts)
    pol.reset()
    rd.reset()
    done = False
    rd.update(env, obs, info, True, status())


def do_step():
    global obs, info, done
    if done:
        return
    obs, _, done, _, info = env.step(pol(obs))
    rd.update(env, obs, info, True, status())
    if a.save and abs(info["t"] - 120.0) < 0.5:
        rd.save(f"{a.save}_mid.png")


restart()
clock, acc, quit_ = pygame.time.Clock(), 0.0, False
while not quit_:
    dt = clock.tick(60) / 1000.0
    for e in pygame.event.get():
        if e.type == pygame.QUIT:
            quit_ = True
        elif e.type == pygame.KEYDOWN and not a.save:
            k = e.key
            if k in (pygame.K_ESCAPE, pygame.K_q):
                quit_ = True
            elif k == pygame.K_SPACE:
                paused = not paused
            elif k == pygame.K_RIGHT and paused:
                do_step()
            elif k == pygame.K_UP:
                speed_i = min(speed_i + 1, len(SPEEDS) - 1)
            elif k == pygame.K_DOWN:
                speed_i = max(speed_i - 1, 0)
            elif k == pygame.K_r:
                restart()
            elif k == pygame.K_n:
                seed += 1
                restart()
            elif k == pygame.K_TAB:
                pol_i = (pol_i + 1) % len(POLS)
                restart()
            elif k == pygame.K_LEFTBRACKET:
                grind = max(350.0, grind - 50.0)
                restart()
            elif k == pygame.K_RIGHTBRACKET:
                grind = min(1100.0, grind + 50.0)
                restart()
            elif k == pygame.K_m:
                mode_i = (mode_i + 1) % len(MODES)
                restart()
            elif k == pygame.K_0:
                rand = 0.0 if rand > 0 else 1.0
                restart()
            elif k == pygame.K_t:
                ctrl_i = (ctrl_i + 1) % len(CTRLS)
                restart()
            elif k == pygame.K_g:
                gain_i = (gain_i + 1) % len(GAINS)
                restart()
            elif k == pygame.K_v:
                marg_i = (marg_i + 1) % len(MARGINS)
                restart()
            elif k == pygame.K_x and not done:
                env.plant.trigger_event(2.5)
                info = env._info(None)
            elif k == pygame.K_h:
                rd.help_on = not rd.help_on
    if a.save:
        while not done:
            do_step()
        rd.save(f"{a.save}_end.png")
        print("saved", a.save, "| outcome:", info["outcome"], "| t:", info["t"])
        break
    if not paused and not done:
        acc += SPEEDS[speed_i] * dt
        while acc >= 1.0 and not done:
            acc -= 1.0
            do_step()
    rd.update(env, obs, info, False, status())
