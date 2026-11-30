import numpy as np
import pytest

from v60_flow_rl import FlowBrewEnv


def mean_rate(ctrl, gain, q=4.0):
    env = FlowBrewEnv(grind_um=850.0, clog_mode="none", rand_scale=0.0)
    env.reset(seed=0, options={"flow_ctrl": ctrl, "pump_gain": gain})
    rates, done = [], False
    while not done:
        _, _, done, _, info = env.step(np.array([q], dtype=np.float32))
        if 55 <= info["t"] <= 80:
            rates.append(info["q_pump"])
    return float(np.mean(rates)) / q


@pytest.mark.parametrize("gain", [0.9, 1.1])
def test_feedforward_alone_inherits_gain_error(gain):
    assert mean_rate("none", gain) == pytest.approx(gain, abs=0.01)


@pytest.mark.parametrize("ctrl", ["trim", "adapt", "full"])
@pytest.mark.parametrize("gain", [0.9, 1.1])
def test_controller_removes_gain_error(ctrl, gain):
    assert mean_rate(ctrl, gain) == pytest.approx(1.0, abs=0.04)
