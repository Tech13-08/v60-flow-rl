import numpy as np
import pytest

from v60_flow_rl.plant import CLOG_MODES, Plant, PumpParams, sample_params, sample_pump


@pytest.mark.parametrize("mode", list(CLOG_MODES))
@pytest.mark.parametrize("seed", range(5))
def test_mass_balance_random_toggles(mode, seed):
    rng = np.random.default_rng(seed)
    plant = Plant(sample_params(rng, clog_mode=mode), pump=sample_pump(rng, 1.0))
    q = 0.0
    for i in range(int(400 / plant.dt)):
        if i % int(rng.integers(5, 80)) == 0:
            q = float(rng.choice([0.0, 0.0, 2.0, 4.0, 6.0]))
        plant.substep(q)
        assert abs(plant.balance_residual()) < 1e-9
        assert min(plant.m_free, plant.v_line, plant.m_drip, plant.M_out) >= 0.0
        assert plant.p.R0 - 1e-9 <= plant.R <= plant.R_max + 1e-9
        assert plant.M_in_true <= plant.M_res0 + 1e-9


def _drain_time(grind_um):
    plant = Plant(sample_params(np.random.default_rng(0), grind_um=grind_um, rand_scale=0.0))
    for _ in range(int(62.5 / plant.dt)):
        plant.substep(4.0)
    t_end_pour = plant.t
    while plant.m_free > 1.0 and plant.t < 900:
        plant.substep(0.0)
    return plant.t - t_end_pour, plant


def test_finer_grind_drains_slower():
    t_fine, _ = _drain_time(500.0)
    t_coarse, _ = _drain_time(900.0)
    assert t_fine > t_coarse


def test_nominal_brew_yield():
    _, plant = _drain_time(700.0)
    assert plant.M_in_true == pytest.approx(250.0, abs=1e-6)
    assert 205.0 < plant.M_out < 225.0   # 250 g minus ~30-45 g retained


def _R_at(mode, t_end=62.0):
    plant = Plant(sample_params(np.random.default_rng(0), grind_um=700.0, clog_mode=mode, rand_scale=0.0))
    while plant.t < t_end:
        plant.substep(3.0)
    return plant.R


def test_event_jumps_resistance():
    assert _R_at("events") > 1.3 * _R_at("mixed")


def test_trigger_event():
    plant = Plant(sample_params(np.random.default_rng(0), rand_scale=0.0))
    r0 = plant.R
    plant.trigger_event(2.0)
    assert plant.R == pytest.approx(2.0 * r0)


def test_pump_gain_scales_true_mass():
    plant = Plant(sample_params(np.random.default_rng(0), rand_scale=0.0),
                  pump=PumpParams(0.9, 0.0, 90.0, -1.0, 0.0))
    for _ in range(int(10 / plant.dt)):
        plant.substep(4.0)
    assert plant.S == pytest.approx(40.0)
    assert plant.M_in_true == pytest.approx(36.0)


def test_pump_nominal_when_not_randomized():
    p = sample_pump(np.random.default_rng(3), 0.0)
    assert p.gain == 1.0 and p.drift == 0.0 and p.slip_t < 0


def test_reservoir_runs_dry_and_conserves():
    plant = Plant(sample_params(np.random.default_rng(0), rand_scale=0.0),
                  pump=PumpParams(1.0, 0.0, 90.0, -1.0, 0.0, res_margin=-100.0))
    for _ in range(int(60 / plant.dt)):
        plant.substep(4.0)
        assert abs(plant.balance_residual()) < 1e-9
    assert plant.M_res0 == pytest.approx(150.0)
    assert plant.M_in_true == pytest.approx(150.0, abs=1e-9)
    assert plant.S == pytest.approx(240.0)   # steps keep counting while the pump runs dry
