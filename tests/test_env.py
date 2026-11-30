import numpy as np
from gymnasium.utils.env_checker import check_env

from v60_flow_rl.env import FlowBrewEnv


def run(env, q, seed=0, options=None):
    obs, info = env.reset(seed=seed, options=options)
    traj, done = [obs], False
    while not done:
        obs, r, term, trunc, info = env.step(np.array([q], dtype=np.float32))
        assert not trunc
        assert abs(info["balance_residual"]) < 1e-9
        traj.append(obs)
        done = term
    return traj, info


def test_check_env():
    check_env(FlowBrewEnv(), skip_render_check=True)


def test_deterministic():
    a, _ = run(FlowBrewEnv(), 3.0, seed=1)
    b, _ = run(FlowBrewEnv(), 3.0, seed=1)
    np.testing.assert_array_equal(np.array(a), np.array(b))


def test_grind_option_sets_hidden_state():
    env = FlowBrewEnv()
    _, i_fine = env.reset(seed=0, options={"grind_um": 450.0})
    _, i_coarse = env.reset(seed=0, options={"grind_um": 950.0})
    assert i_fine["grind_um"] == 450.0 and i_coarse["grind_um"] == 950.0
    assert i_fine["params"]["R0"] > i_coarse["params"]["R0"]
    g = {env.reset(seed=s)[1]["grind_um"] for s in range(5)}
    assert len(g) == 5   # grind=None randomizes per episode


def test_terminates_by_300s():
    for q in (0.0, 3.0, 6.0):
        _, info = run(FlowBrewEnv(), q)
        assert info["t"] <= 300.0 + 1e-6 and info["outcome"] is not None


def test_bloom_pours_50g_then_holds_until_45s():
    env = FlowBrewEnv(grind_um=700.0, rand_scale=0.0)
    env.reset(seed=0)
    q = np.array([4.0], dtype=np.float32)
    for _ in range(44):
        _, _, term, _, info = env.step(q)
    assert abs(info["M_in_true"] - 50.0) < 0.5 and not term
    for _ in range(6):
        _, _, term, _, info = env.step(q)
    assert info["M_in_true"] > 52.0


def test_info_has_flow_signals():
    env = FlowBrewEnv(grind_um=700.0, rand_scale=0.0)
    env.reset(seed=0)
    _, _, _, _, info = env.step(np.array([4.0], dtype=np.float32))
    assert info["q_target"] == 4.0 and info["q_motor"] > 0 and info["q_pump"] > 0 and info["q_in"] >= 0


def test_flow_ctrl_modes_run_under_pump_variance():
    for mode in ("none", "trim", "adapt", "full"):
        env = FlowBrewEnv(rand_scale=1.0, flow_ctrl=mode)
        _, info = run(env, 3.5, seed=2)
        assert info["outcome"] is not None


def test_scale_cap_bounds_overdelivery():
    for gain in (1.05, 1.10):
        env = FlowBrewEnv(grind_um=850.0, clog_mode="none", rand_scale=0.0)
        env.reset(seed=0, options={"pump_gain": gain, "flow_ctrl": "none"})
        done = False
        while not done:
            _, _, done, _, info = env.step(np.array([4.0], dtype=np.float32))
        assert info["outcome"] != "abort_fault"
        assert 248.0 < info["M_in_true"] < 254.0


def test_dry_reservoir_triggers_fault():
    env = FlowBrewEnv(grind_um=850.0, clog_mode="none", rand_scale=0.0)
    env.reset(seed=0, options={"res_margin": -80.0, "flow_ctrl": "none"})
    done = False
    while not done:
        _, _, done, _, info = env.step(np.array([4.0], dtype=np.float32))
    assert info["outcome"] == "abort_fault"
    assert info["M_in_true"] <= 170.0 + 1e-9
