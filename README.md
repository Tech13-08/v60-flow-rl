# V60 Flow RL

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

## Planned RL model

The first RL implementation should be **recurrent PPO**:

- actor and critic based on an MLP plus an LSTM or GRU;
- one continuous Gaussian or squashed-Gaussian action for target flow;
- recurrent hidden state acting as an inferred latent state for hidden episode parameters;
- episode reset of recurrent state;
- sequences kept with their hidden-state boundaries during rollout and optimization;
- measured observations only for the actor;
- privileged environment diagnostics optionally available to the critic during training through an asymmetric actor-critic setup.

LSTM is the primary intended memory model because its separate cell state is useful for preserving slow context across bloom and clog stages.
GRU should be treated as a drop-in ablation candidate because it has fewer parameters and may train faster if it captures the same latent behavior.
Recurrent SAC or frame-stacked SAC/TD3 may be used as later benchmarks once the environment and reward shaping are validated.

An asymmetric actor-critic should be tested after a plain measurement-only PPO baseline:

- the critic may receive hidden or privileged state during training;
- the actor must still use only measured observations;
- deployment therefore has no privileged-state dependency;
- the critic may improve value estimates and sample efficiency if it does not overfit to features the actor cannot infer.

The RL policy should supervise the PI/pump control chain rather than replacing it.
For a supervised flow target \(q_{\text{target}}\), the existing pump controller can provide feedforward and correction before the plant receives a motor command.

The PPO reward should use the existing environment rewards, with success for completing the brew and penalties for:

- episode time and late pouring;
- guard trips and pump switching;
- abrupt flow changes;
- excess hold-up;
- bed clogging;
- faults and overflow.

A history window or recurrent policy should improve adaptation compared with a stateless policy.

## Still to implement

- A real training entry point and PPO configuration.
- Recurrent rollout collection with correct episode and sequence state handling.
- PPO training dependencies and reproducible training defaults.
- Training and checkpoint scripts.
- Learned policy comparison against constant-flow and PI baselines.
- Quantitative metrics for success rate, completion time, guard trips, hold-up, pump toggles, and flow smoothness.
- A trained-policy option in the Pygame viewer.
- Hyperparameter sweeps and domain-randomization curricula.
- Optional model-based or latent-state experiments only if recurrent PPO is insufficient.
- Hardware integration is not yet implemented.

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