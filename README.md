# V60 Flow RL

Note: This project was AI-assisted.

A Gymnasium simulation and reinforcement-learning project for controlling a V60-style pour-over brew.
The goal is to learn a flow policy that adapts to changes in grind, bed resistance, pump behavior, and reservoir conditions while a lower-level controller handles pump execution.

## Project direction

The original project proposal used separate slow planning and fast PID control tiers.
The repository has since narrowed the design: it is **concurrent supervisor RL with a PI controller**, not hierarchical RL or meta-RL.

The planned control split is:

1. A recurrent RL policy observes the measured brew state and chooses a target flow rate once per second.
2. A PI/pump controller performs the lower-level correction and converts the target into a pump command.
3. A safety guard may inhibit the pump when measured hold-up or drainage indicates a fault.

The PI baseline is not a full PID controller: it uses proportional and integral terms.

## Why the plan changed

- **The RL layer was renamed from meta-RL/hierarchical RL to supervisor RL.** This avoids implying that the PI controller is an RL model with a separate reward function. The PI/pump controller is a conventional controller interface, while the RL policy supervises its target flow.
- **The low-level controller is PI rather than PID.** Derivative control would amplify load-cell noise, quantization, discrete 1-second steps, and post-stop drip. Integral action is useful for removing steady-state mass error, while the RL policy and safety guard handle timing and predictive adjustments. A PI loop also has fewer tuning parameters and avoids derivative kick when guard vetoes or target steps occur.
- **RL decisions run at 1 Hz instead of every 5 seconds.** The environment has 300-second episodes, second-by-second timers, guard lockouts, bloom milestones, and suddenly changing clogs. A 1 Hz cadence reduces stale-action delay; smooth flow is produced through action changes, reward penalties, pump dynamics, and inner-controller behavior rather than by holding coarse 5-second targets.
- **The proposed AeroPress geometry became a V60-style pour-over.** AeroPress pressing and gravity-only drip brewing do not offer the same need for controlled agitation and clog-sensitive flow modulation. A V60 uses changing hydrostatic head, fine migration, bed resistance, and pulse pouring, making target-flow control more relevant.
- **The environment uses a fixed `15 g` coffee / `250 g` water benchmark.** This provides consistent baselines, retention, milestones, and reward targets instead of mixing brew-ratio learning with the core flow-control problem.
- **Episode randomization is limited to the variables that most directly test transport and control.** Temperature decay is not modeled as a separate state because, over a 3–5 minute brew, its likely viscosity effect is less central than grind-dependent resistance and pump variation. A fixed recipe, bed resistance, clog regime, pump gain/drift/slip, absorption, and sensor variation provide enough randomness without diluting the task.
- **The plant uses effective resistance and conserved mass flow instead of a full Darcy/thermal model.** Bed thickness, permeability, and area cannot be identified independently from reservoir and cup mass alone, so they are represented as one effective resistance state. Line and drip buffers, capped absorption, and exact mass conservation capture startup lag, overrun, faults, and actuator behavior while keeping rollouts fast.
- **Real hardware is still a possible future goal, but it is out of scope for the current milestone.** A future hardware implementation would use V60 geometry rather than AeroPress; budget and engineering difficulty make it secondary to a validated simulator and RL system.

## Current implementation

- A deterministic, mass-conserving V60 plant simulation.
- Gymnasium environment `V60Flow-v0` with a continuous action space:
  - one flow target from `0` to `6 g/s`
- Measured-only observations at `1 Hz`, including delivered mass, cup mass, excess water, flow estimates, bloom state, and guard state.
- Hidden episode parameters for grind size, bed resistance, clogging behavior, absorption, sensor noise, pump gain/drift/slip, and reservoir margin.
- A bloom phase that delivers `50 g`, pauses until `45 s`, and then continues to `250 g`.
- A PI baseline and constant-flow baselines.
- A pump controller with feedforward, cumulative-mass trim, and optional gain adaptation.
- A safety guard for excess hold-up, stalled drainage, persistent inhibit, dry reservoir, overflow, and scale disagreement.
- Pygame visualization and scripts for baseline evaluation, pump testing, feasibility checks, and live viewing.
- Tests for environment behavior, mass conservation, plant dynamics, pump correction, baselines, and fault detection.

The RL-relevant hidden state is not included directly in the observation.
The environment follows a partially observable RL formulation.
The PI controller and its integral state may help represent this history, while future recurrent policies may use an LSTM or GRU to infer a latent belief about hidden grind, clogging, and pump conditions.

## Recipe model

The simulated benchmark uses:

- `15 g` coffee to `250 g` water.
- A 1:16.67 brew ratio.
- Five `50 g` cumulative mass stages.
- A `50 g` bloom followed by a fixed bloom rest until `45 s`.
- Four subsequent stages controlled toward `250 g` within a `300 s` episode limit.
- A Hario V60 Size 02 for the intended hardware geometry.

The protocol is inspired primarily by James Hoffmann's 1-Cup V60 technique, especially the `15 g : 250 g` ratio and bloom/drawdown structure:

- [James Hoffmann — The Ultimate V60 Technique](https://www.youtube.com/watch?v=1oB1oDrDkHM&t=203s)

The five-stage implementation is a project adaptation of pulse-pouring ideas rather than a claim to reproduce a published recipe exactly.
The 4:6 method is also a conceptual influence on staged pours, but it is not included as a direct claimed source or exact implementation.

## Implemented RL model

The RL implementation is hand-rolled PyTorch PPO (no RL library), in `scripts/ppo.py` (MLP core, memoryless) and `scripts/ppo_lstm.py` (LSTM core, recurrent), with `scripts/probe_collect.py` and `scripts/probe.py` for the memory probe. The policy observes measured brew state only and chooses a target flow rate once per second; the inner pump controller and safety guard handle lower-level correction. PI and constant-flow controllers are the classical baselines.

Training scripts take positional seed, PPO mode, and flow_ctrl arguments. For example, this trains LSTM seed 0 in clip mode with the full inner controller, matching the reported configuration:

```
uv run python scripts/ppo_lstm.py 0 clip full
```

Reported runs: 1M steps, rollout length 2048, discount 0.995, GAE lambda 0.96, PPO clip epsilon 0.2, 10 epochs per batch. Policies were trained under both the original clog weight (w_clog = 0.02) and a strengthened one (w_clog = 0.2).

## Results summary

With the strengthened clog penalty, the LSTM policy clogged about 50% less than PI under agitation clogs and 40% less under head clogs at a 6-minute limit, where both finished 100% of those tests. On a 100-brew random mix it finished 95% of the possible episodes versus 100% for PI, with clogging 1.24 versus 1.72 and a slightly longer brew time. A linear probe showed LSTM memory encodes hidden clog and grind state better than raw sensors (combined R-squared 0.46 for clog level, 0.60 for grind), although the memoryless MLP prevented clogs about as well. Full method and results are in the final report.

## Known gaps

- The fixed-episode evaluator, result data, and figure-generation scripts are not yet committed, so reported results cannot yet be regenerated end to end from this repository.
- Model checkpoints are intentionally not committed.
- Hardware integration is not implemented.

## Requirements

Python 3.13 or newer is required.

Install dependencies from the project environment:

```bash
uv sync
```

Run the tests:

```bash
uv run pytest
```

Open the interactive simulator:

```bash
uv run python scripts/watch.py
```

Run a baseline comparison:

```bash
uv run python scripts/eval_baselines.py 10
```
