from v60_flow_rl import FlowBrewEnv
from v60_flow_rl.baselines import PIBaseline


def test_pi_completes_nominal_brew():
    env = FlowBrewEnv(grind_um=700.0, rand_scale=0.0)
    pi = PIBaseline()
    obs, _ = env.reset(seed=0)
    pi.reset()
    done = False
    while not done:
        obs, _, done, _, info = env.step(pi(obs))
    assert info["outcome"] == "success" and abs(info["balance_residual"]) < 1e-9
