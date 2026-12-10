# V60 Flow RL: results

Everything here can be regenerated with the scripts listed in [Reproducing](#reproducing). Figures are in `figures/`.

## Summary

- **Recurrent PPO works on the brew task.** An LSTM policy (PPO-clip, whole episodes as sequences) and an MLP baseline both learn a full brew within ~10k steps and reach PI-level reliability.
- **The LSTM's memory encodes the hidden coffee-bed state.** A linear readout of its hidden state predicts the hidden clog level with R² = 0.41 vs 0.34 from the current sensors alone, and grind size with 0.59 vs 0.51 (held-out episodes).
- **The concurrent PI/pump layer matters.** With a weak, drifting pump, turning the low-level flow controller off costs PI about 34 reward points and the LSTM about 33.
- **With a clog-weighted reward, RL learns to prevent clogs.** With a 6-minute limit, the LSTM finishes 100% of clog-prone brews (same as PI60) while clogging 48% less on agitation-driven clogs and 40% less on head-driven clogs, by pouring gentler and keeping less water on the bed. The cost is a ~20-30 s longer brew.
- **Caveat: RL lands on the tradeoff curve of simple controllers, not beyond it.** A slower PI setting or a plain constant 2 g/s pour gets similar clogging at the same brew time. The LSTM adapts its pour rate to grind size (more than the MLP), but it pours 27-47% slower than PI60 at every grind, including fine grinds where that causes timeouts (95% vs 100% on the random mix).

## 1. What was added

| File | What |
|---|---|
| `scripts/ppo.py` | PPO-clip with an MLP policy and value net (ported from a CS258 assignment) |
| `scripts/ppo_lstm.py` | Recurrent PPO: LSTM policy and value nets, whole-episode minibatches with padding and masking |
| `scripts/probe_collect.py`, `scripts/probe.py` | Memory probe: record LSTM hidden states with the true hidden variables, then fit a linear readout |
| `scripts/compare.py` | Fixed-episode comparison of all policies and baselines (5-minute limit) |
| `scripts/eval_6min.py` | Final 6-minute comparison, PI/constant sweep, grind-adaptation analysis and figures |
| `scripts/plot.py` | Learning-curve figures |
| `scripts/plot_probe.py` | Probe figure |
| `src/v60_flow_rl/config.py`, `env.py` | Reward changes (section 2.2) and `t_max = 360` |

## 2. Setup

### 2.1 Environment checks (before training)
The bare plant passed 18/18 physics checks: exact mass conservation (worst residual 9e-12 g), steady state matching the closed-form Darcy solution, drawdown slowing with head and with finer grind, absorption capped at retention, overflow ordering, and realistic brew times. (These pre-training check scripts are not included in the repo; the findings are summarized here.)

The reward check found two problems, which we fixed before or during training:

1. **Faster was always better.** Sub-2-minute brews scored highest, and dumping at max flow tied PI. We added an early-finish penalty on success: `0.3 * max(0, 180 - t)` (`tpoopearly`, `wpooplarly` in `RewardConfig`). After this, the best-scoring window is 3:00-3:30.
2. **Clogging barely mattered.** With `w_clog = 0.02` the clog term was ~1-3 points per episode vs +20 for finishing. We raised it to `w_clog = 0.2` for the "clog reward" runs. Gentle pouring then outranks dumping (constant 2.5 g/s: -52.7 vs max flow: -58.6), and the spread between careful and careless control grew from ~1.5 to ~6 points.

### 2.2 Algorithms
- **PPO-clip** (ε = 0.2, 10 epochs per batch, γ = 0.995, GAE λ = 0.96, policy lr 3e-4, value lr 1e-3, advantage normalization, rewards scaled by 1/10 for learning).
- **Policy:** Gaussian with tanh mean and state-independent log-std. The action in [-1, 1] maps to a 0-6 g/s target flow via `3 * (a + 1)`. That target goes to the env's pump controller (concurrent supervisor setup).
- **MLP:** 18 → 128 → 128 → 1 (ReLU). Minibatches are 64 random steps.
- **LSTM:** 18 → 128 (ReLU) → LSTM(64) → 1, with a matching value net. Rollouts collect whole episodes (≥2048 steps per update, never splitting an episode). `learn()` pads episodes to `t_max` steps, runs the LSTM over each from a zero hidden state, and masks the padding. Minibatches are 2 episodes.
- Every episode end (success, timeout, abort) is a true terminal (no bootstrapping). 1M environment steps per run.

### 2.3 Training runs

| Files | Network | Reward | Brew limit | Pump controller | Seeds |
|---|---|---|---|---|---|
| `ppo_clip_seed{2,3}_full` | MLP | original (`w_clog` 0.02) | 5 min | full | 2* |
| `lstm_clip_seed{1,2,3}_full` | LSTM | original | 5 min | full | 3 |
| `lstm_clip_seed{1,2,3}_none` | LSTM | original | 5 min | **off** | 3 |
| `mlpclog_clip_seed{1,2,3}_full` | MLP | clog (`w_clog` 0.2) | 5 min | full | 3 |
| `lstmclog_clip_seed{1,2,3}_full` | LSTM | clog | 5 min | full | 3 |
| `lstm6min_clip_seed{1,2,3}_full` | LSTM | clog | 6 min | full | 3 |

\*MLP seed 1 was lost to a file-name collision. All runs include the early-finish penalty. Baselines: the repo's PI controller (`PIBaseline`, which modulates flow to hold the measured excess water on the bed at a setpoint: 60 g = "PI60", 30 g = "PI30") and constant flow.

`figures/fig_learning_success.png`, `fig_learning_time.png`, `fig_learning_return_orig.png`, `fig_learning_return_clog.png`: every setup reaches roughly its final level within the first ~0.1-0.4M steps and then stays flat. Returns are only comparable within one reward version, and the 6-minute runs were evaluated with a 6-minute limit during training.

## 3. Main comparison (5-minute limit)

`python scripts/compare.py models 150`: 150 fixed episodes, the same for every policy (random grind 400-1000 µm, random clog mode, random pump). 30 are impossible for every policy (very fine grinds) and are excluded from "success". Scored with the clog reward.

| Policy | Seeds | Success | Brew time | Peak clog (R/R0) | Guard trips/ep |
|---|---|---|---|---|---|
| PI60 | - | 100.0% | 190 s | 2.58 | 0.01 |
| PI30 | - | 95.8% | 198 s | 2.29 | 0.01 |
| constant 3.5 g/s | - | 99.2% | 194 s | 2.75 | 0.60 |
| MLP (orig. reward) | 2 | 96.2 ± 1.2% | 210 s | 2.20 | 0.03 |
| LSTM (orig. reward) | 3 | 96.7 ± 2.4% | 198 s | 2.36 | 0.21 |
| LSTM, controller off | 3 | 100.0% | 186 s | 2.68 | 0.67 |
| MLP (clog reward) | 3 | 99.7 ± 0.4% | 194 s | 2.62 | 0.69 |
| **LSTM (clog reward)** | 3 | 95.0 ± 0.7% | 208 s | **2.14** | 0.00 |

On the original reward, all policies were within ~2 reward points of each other: the task leaves little room above PI on score. With the clog reward, the MLP converged to PI-like behavior (same clogging, same speed). Only the LSTM learned a gentler, lower-clog style.

### 3.1 Concurrent controller ablation
Stress test (`compare.py models 60 stress`): 650 µm grind, a guaranteed sudden fines-slug clog, pump at 0.88 gain.

| | Pump controller on | Pump controller off |
|---|---|---|
| PI60 | -34.1 return, 100% success | -68.5, 95% |
| LSTM (orig. reward) | -38.1, 97% | -71.3, 95% |

The low-level trim and gain adaptation compensate the weak pump. Without it, both the classic and the learned supervisor lose about 33-34 points.

## 4. Memory probe

`python scripts/probe_collect.py models/lstm_clip_seed1_full` then `python scripts/probe.py`. 100 episodes (22,157 steps). Least-squares linear readout fit on episodes 0-69, R² on episodes 70-99.

| Predict | Current sensors (18 obs) | LSTM memory (h + c, 128) | Memory + sensors |
|---|---|---|---|
| Hidden clog level (R/R0) | 0.34 | **0.41** | 0.46 |
| Hidden grind size | 0.51 | **0.59** | 0.60 |

A regression on the last 10 observations stacked gave 0.36 / 0.53, so the memory beats a short sensor history too. The LSTM's memory carries information about the hidden bed that the current reading doesn't. Pump gain is already well predicted from the sensors (~0.57), and memory adds nothing there. `figures/fig_probe.png` (`python scripts/plot_probe.py`).

## 5. Clog prevention with a 6-minute limit

`python scripts/eval_6min.py models` Models trained with the 5-minute limit see time as t/300. In the 6-minute env their time input is rescaled by 360/300, so they read the clock exactly as in training. Same fixed episodes for every policy.

| Test | PI60 | PI30 | MLP (orig.) | LSTM (clog reward) | LSTM (clog, 6-min trained) |
|---|---|---|---|---|---|
| Random mix: success | 100% | 96.7% | 98.9% | 94.8% | 93.0% |
| Random mix: extra clog (peak R/R0 - 1) | 1.72 | 1.41 | 1.29 | **1.24** | 1.30 |
| Agitation clogs 600 µm: success | 100% | 100% | 100% | 100% | 100% |
| Agitation clogs: extra clog | 0.95 | 0.72 | 0.56 | **0.49** | 0.55 |
| Head clogs 600 µm: success | 100% | 100% | 100% | 100% | 100% |
| Head clogs: extra clog | 0.62 | 0.46 | 0.47 | **0.37** | 0.45 |
| Sudden clog + weak pump: extra clog | 1.84 | 1.71 | **1.60** | 1.63 | 1.62 |
| Brew time (successful) | 214-230 s | 223-245 s | 234-246 s | 230-251 s | 225-253 s |

On clog-prone grinds the LSTM matches PI60's reliability with 48% (agitation) / 40% (head) less extra clogging. Retraining with the 6-minute limit gave no further improvement. `figures/fig_6min_clog.png`, `figures/fig_6min_success.png`.

## 6. Tradeoff vs. simple controllers

The same episodes run over a sweep of PI setpoints (10-90 g of excess water) and constant flows (1.5-3.5 g/s). `figures/fig_tradeoff_random.png`, `fig_tradeoff_agitation.png`, `fig_tradeoff_head.png`.

- Slower settings also clog less. On the random mix, **constant 2.0 g/s** reaches 100% success with extra clog 1.30 at 233 s, close to the LSTM (95%, 1.24, 230 s).
- On agitation clogs, slow constant flow is at least as good as RL (constant 2.0: 0.53 at 237 s; constant 1.5: 0.36 at 251 s; LSTM: 0.49 at 251 s).
- On head clogs, the LSTM sits slightly beyond both families (0.37 at 246 s vs PI15 0.37 at 257 s, constant 1.5 0.37 at 251 s).

**Conclusion:** RL finds a good speed-vs-clogging operating point automatically, but a well-chosen fixed setting is competitive. The "less clogging than PI60" result mostly reflects PI60 being a fast setting.

## 7. Does the policy adapt to grind?

10 episodes per grind, random clog modes and pump. `figures/fig_grind_flow.png`, `fig_grind_pool.png`, `fig_grind_success.png`.

| Grind | PI60 flow / pooled water | MLP | LSTM (clog reward) |
|---|---|---|---|
| 450 µm | 1.24 g/s / 74 g (50% success) | 1.28 / 54 (35%) | 0.91 / 45 (27%) |
| 650 µm | 2.02 / 67 | 1.71 / 38 | 1.43 / 35 |
| 950 µm | 4.10 / 58 | 2.14 / 20 | 2.17 / 24 |

The LSTM adapts its pour rate to the grind (2.4× from fine to coarse, vs 1.7× for the MLP), in the right direction. But it is gentler than PI at every grind. On very fine grinds, where more water on the bed is needed to drain in time, that gentleness causes the timeouts that explain its 95% on the random mix.

## 8. Limitations and future work
- **Little headroom above classic control:** on score and success, no learned policy clearly beats PI. The benchmark's hidden variation is small enough that one well-tuned fixed setting works across most conditions.
- **The memory is not used for strong adaptation:** the probe shows the hidden state is encoded, but the policy only partly turns it into grind-specific behavior, and it never learns to push harder on fine grinds.
- **Evaluation:** 3 seeds (2 for the original-reward MLP), 40-150 fixed episodes per test, and the 6-minute numbers for 5-minute-trained models rely on the time rescaling above.
- **Future work:** environments where no fixed setting works (wider grind and pump variation, mid-brew grind or clog regime changes), warm-starting from PI (behavior cloning) before PPO, and a fine-grind curriculum.

## Reproducing

The trained runs are not in git. To reproduce, put them in a `models/` folder in the repo root (`<name>.npy` = training log, `<name>_polpol.pt` = policy, `<name>_valval.pt` = value net), then run from the repo root:

```
python scripts/compare.py models 150            # section 3 (5-min limit)
python scripts/compare.py models 60 stress      # section 3.1 (controller ablation)
python scripts/compare.py models 60 prevent agitation 600
python scripts/compare.py models 60 prevent head 600
python scripts/probe_collect.py models/lstm_clip_seed1_full
python scripts/probe.py                         # section 4 numbers
python scripts/plot_probe.py                    # section 4 figure
python scripts/eval_6min.py models              # sections 5-7 + figures (~15 min)
python scripts/plot.py models                   # learning curves
```
Plotting needs matplotlib (`pip install matplotlib`). Saved outputs of these runs are in `results/` and `figures/`. `results/compare_5min_original_reward.txt` was produced with `w_clog = 0.02` in `config.py`; every other output uses the current `w_clog = 0.2`.

**Settings for every reported run:** PPO mode `clip` (ε 0.2, 10 epochs) for both MLP and LSTM. Pump controller on = `flow_ctrl="full"` (feedforward + cumulative mass trim + gain adaptation), off = `flow_ctrl="none"` (feedforward only); guard, bloom gating and lockout stay active in both.

**Retraining:** `python scripts/ppo.py <seed> clip full` and `python scripts/ppo_lstm.py <seed> clip <full|none>`. `config.py` currently has `t_max = 360` and `w_clog = 0.2` (the settings of the `lstm6min_*` runs). The 5-minute runs used `t_max = 300` (and `val = 300` padding in `ppo_lstm.py`), and the original-reward runs used `w_clog = 0.02`. Set those, and the output-name prefix at the bottom of the script, before retraining a given setup.
