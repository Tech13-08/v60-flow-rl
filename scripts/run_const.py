"""Constant-flow sanity runs: shows how provisional thresholds interact with grind."""
import numpy as np

from v60_flow_rl import FlowBrewEnv

print("Deterministic (rand_scale=0):")
print(f"{'grind':>6} {'q':>4} {'outcome':>15} {'t':>6} {'trips':>5} {'peakEx':>7} {'M_out':>6} {'R/R0':>5}")
for grind in (450, 600, 700, 850, 950):
    for q in (2.5, 4.0):
        env = FlowBrewEnv(grind_um=grind, rand_scale=0.0)
        env.reset(seed=0)
        done, rmax = False, 1.0
        while not done:
            _, _, done, _, i = env.step(np.array([q], dtype=np.float32))
            rmax = max(rmax, i["R_ratio"])
        print(f"{grind:>6} {q:>4} {i['outcome']:>15} {i['t']:>6.0f} {i['guard_trips']:>5} "
              f"{i['peak_excess']:>7.1f} {i['M_out_true']:>6.1f} {rmax:>5.2f}")

print("\nRandomized (rand_scale=1, 30 episodes per grind, q=3.5):")
for grind in (450, 700, 950):
    env = FlowBrewEnv(grind_um=grind)
    outs = {}
    for s in range(30):
        env.reset(seed=s)
        done = False
        while not done:
            _, _, done, _, i = env.step(np.array([3.5], dtype=np.float32))
        outs[i["outcome"]] = outs.get(i["outcome"], 0) + 1
    print(grind, outs)
