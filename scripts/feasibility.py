"""No-clog bound: can ANY policy finish before 300 s at this grind? (clog_mode='none')"""
import numpy as np

from v60_flow_rl import FlowBrewEnv
from v60_flow_rl.baselines import ConstantFlow

print("no-clog bound, constant 5.0 g/s: success% | median t_succ  (rand_scale 0 / 1)")
for grind in (400, 450, 500, 550, 700, 950):
    out = []
    for rs in (0.0, 1.0):
        env = FlowBrewEnv(grind_um=grind, clog_mode="none", rand_scale=rs)
        pol, ok, ts = ConstantFlow(5.0), 0, []
        n = 1 if rs == 0.0 else 30
        for s in range(n):
            obs, _ = env.reset(seed=s)
            done = False
            while not done:
                obs, _, done, _, i = env.step(pol(obs))
            if i["outcome"] == "success":
                ok += 1
                ts.append(i["t"])
        out.append(f"{100 * ok / n:4.0f}% | {np.median(ts) if ts else float('nan'):5.0f}s")
    print(f"  {grind}: {out[0]}   /   {out[1]}")
