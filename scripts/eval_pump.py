"""Does the flow control loop remove pump gain error? Constant 4 g/s target, clean bed (no clogging).
F after a cell = the run aborted with a step-vs-scale divergence fault."""
import numpy as np

from v60_flow_rl import FlowBrewEnv

MODES = ["none", "trim", "adapt", "full"]
Q = 4.0


def run(env, seed, options):
    env.reset(seed=seed, options=options)
    rates, bloom_err, done = [], None, False
    while not done:
        _, _, done, _, i = env.step(np.array([Q], dtype=np.float32))
        if 55 <= i["t"] <= 80:
            rates.append(i["q_pump"] / Q)
        if bloom_err is None and i["t"] >= 46:
            bloom_err = i["M_in_true"] - 50.0
    return (np.mean(rates) if rates else np.nan), bloom_err, i["M_in_true"] - 250.0, i["outcome"]


print("fixed pump gain error: delivered/target flow at t=55-80 s | bloom error (g) | total error (g)")
print(f"{'gain':>5}" + "".join(f"{m:>27}" for m in MODES))
env = FlowBrewEnv(grind_um=850.0, clog_mode="none", rand_scale=0.0)
for g in (0.85, 0.90, 0.95, 1.05, 1.10, 1.15):
    cells = []
    for m in MODES:
        r, b, t, o = run(env, 0, {"pump_gain": g, "flow_ctrl": m})
        b = np.nan if b is None else b
        cells.append(f"{r:6.3f} | {b:+5.1f} | {t:+6.1f}{'F' if o == 'abort_fault' else ' '}")
    print(f"{g:>5.2f}" + "".join(f"{c:>27}" for c in cells))

print("\nrandomized pump (gain error, drift, slip), 30 seeds, clean bed:")
print(f"{'ctrl':>6}{'mean|rate err|%':>17}{'rms bloom err g':>17}{'rms total err g':>17}{'faults':>8}")
env = FlowBrewEnv(grind_um=850.0, clog_mode="none", rand_scale=0.0, pump_rand=1.0)
for m in MODES:
    out = [run(env, s, {"flow_ctrl": m}) for s in range(30)]
    a = np.array([[o[0], o[1] if o[1] is not None else np.nan, o[2]] for o in out])
    nf = sum(o[3] == "abort_fault" for o in out)
    print(f"{m:>6}{100 * np.nanmean(np.abs(a[:, 0] - 1)):>17.1f}"
          f"{np.sqrt(np.nanmean(a[:, 1] ** 2)):>17.2f}{np.sqrt(np.nanmean(a[:, 2] ** 2)):>17.2f}{nf:>8d}")
