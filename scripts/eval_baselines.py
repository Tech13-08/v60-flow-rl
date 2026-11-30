"""Compare constant-flow policies and PI baselines across grinds and clog modes."""
import sys
from collections import defaultdict

import numpy as np

from v60_flow_rl import FlowBrewEnv
from v60_flow_rl.baselines import ConstantFlow, PIBaseline
from v60_flow_rl.plant import CLOG_MODES as _ALL

CLOG_MODES = [m for m in _ALL if m != "none"]

N_SEEDS = int(sys.argv[1]) if len(sys.argv) > 1 else 10
GRINDS = (450, 550, 700, 850, 950)
POLICIES = {
    "c2.5": ConstantFlow(2.5),
    "c3.5": ConstantFlow(3.5), "c5.0": ConstantFlow(5.0),
    "PI30": PIBaseline(target=30.0), "PI60": PIBaseline(target=60.0),
}
CONSTS = [n for n in POLICIES if n.startswith("c")]


def episode(env, pol, seed, grind, mode):
    obs, _ = env.reset(seed=seed, options={"grind_um": grind, "clog_mode": mode})
    pol.reset()
    done, ret = False, 0.0
    while not done:
        obs, r, done, _, info = env.step(pol(obs))
        ret += r
    return ret, info


res = {}   # (policy, grind, mode, seed) -> (return, info)
env = FlowBrewEnv()
for name, pol in POLICIES.items():
    for grind in GRINDS:
        for mode in CLOG_MODES:
            for s in range(N_SEEDS):
                res[(name, grind, mode, s)] = episode(env, pol, s, grind, mode)

print(f"{N_SEEDS} seeds x {len(CLOG_MODES)} clog modes per cell\n")
print(f"{'policy':<7}{'grind':>6}{'succ%':>7}{'t_succ':>8}{'return':>8}{'trips':>7}{'peakEx':>8}{'toggles':>8}")
for name in POLICIES:
    for grind in GRINDS:
        cell = [v for k, v in res.items() if k[0] == name and k[1] == grind]
        succ = [i for _, i in cell if i["outcome"] == "success"]
        print(f"{name:<7}{grind:>6}{100 * len(succ) / len(cell):>7.0f}"
              f"{(np.mean([i['t'] for i in succ]) if succ else float('nan')):>8.0f}"
              f"{np.mean([r for r, _ in cell]):>8.1f}"
              f"{np.mean([i['guard_trips'] for _, i in cell]):>7.2f}"
              f"{np.mean([i['peak_excess'] for _, i in cell]):>8.0f}"
              f"{np.mean([i['pump_toggles'] for _, i in cell]):>8.1f}")

print("\nsuccess % by clog mode (all grinds)")
print(f"{'policy':<7}" + "".join(f"{m:>13}" for m in CLOG_MODES))
for name in POLICIES:
    row = [np.mean([v[1]["outcome"] == "success" for k, v in res.items() if k[0] == name and k[2] == m])
           for m in CLOG_MODES]
    print(f"{name:<7}" + "".join(f"{100 * x:>13.0f}" for x in row))

print("\nfeasibility proxy: % episodes where ANY constant rate succeeds, by grind")
for grind in GRINDS:
    keys = {(k[2], k[3]) for k in res if k[1] == grind}
    ok = sum(any(res[(n, grind, m, s)][1]["outcome"] == "success" for n in CONSTS) for m, s in keys)
    print(f"  {grind}: {100 * ok / len(keys):.0f}%")

print("\nmean return by clog mode: best constant vs PI60 (higher is better)")
for m in CLOG_MODES:
    def mr(n): return np.mean([v[0] for k, v in res.items() if k[0] == n and k[2] == m])
    best = max(CONSTS, key=mr)
    print(f"  {m:<12} best const {best}: {mr(best):7.1f}   PI30: {mr('PI30'):7.1f}   PI60: {mr('PI60'):7.1f}")
