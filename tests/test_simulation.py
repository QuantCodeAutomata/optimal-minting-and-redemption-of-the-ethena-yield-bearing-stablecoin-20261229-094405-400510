"""Euler-Maruyama simulation of the closed loop (paper Section 5)."""

import numpy as np
import pytest

from data.generate_synthetic import brownian_increments
from src import config
from src.simulation import (
    normalized_pnl,
    path_diagnostics,
    replication_summary,
    simulate_closed_loop,
)

INITIAL = (config.D0, config.N0, config.Z0, config.X0)


def simulate(params, gains, seeds, n_steps=200, dt=1e-3):
    """Short closed-loop simulation from the Section 5 initial state."""
    dw, db = brownian_increments(seeds, n_steps, dt, params.eta)
    return simulate_closed_loop(params, gains, INITIAL, dw, db, dt), dw, db


def test_one_step_by_hand(params, gains):
    dw, db, dt = np.array([[0.01]]), np.array([[-0.02]]), 1e-3
    paths = simulate_closed_loop(params, gains, INITIAL, dw, db, dt)
    d, n, z = 0.01, 90.0, 100.0
    gamma = gains.gamma_n * n + gains.gamma_d * d + gains.gamma_z * z + gains.gamma_0
    carry = 3.0 * d - 2.0 * 0.01 + 2.0 * 5e-5 * n + 0.04 + 1e-4 * gamma
    assert paths.n[0, 1] == pytest.approx(n + gamma * dt)
    assert paths.d[0, 1] == pytest.approx(
        d + (-2.0 * (d - 0.01 + 5e-5 * n) - 1e-4 * gamma) * dt + 0.02 * 0.01
    )
    assert paths.d0[0, 1] == pytest.approx(d - 2.0 * (d - 0.01 + 5e-5 * n) * dt + 0.02 * 0.01)
    assert paths.z[0, 1] == pytest.approx(z + (1.0 + 0.5 * d) * dt + 5.0 * -0.02)
    assert paths.x[0, 1] == pytest.approx((carry * n - 5e-4 * gamma**2) * dt - 0.02 * n * 0.01)


def test_states_do_not_depend_on_future_increments(params, gains):
    paths, dw, db = simulate(params, gains, [5])
    dw_changed, db_changed = dw.copy(), db.copy()
    dw_changed[:, 100:] *= -1.0
    db_changed[:, 100:] *= -1.0
    changed = simulate_closed_loop(params, gains, INITIAL, dw_changed, db_changed, 1e-3)
    for name in ("d", "n", "z", "x", "d0"):
        assert np.array_equal(getattr(paths, name)[:, :101], getattr(changed, name)[:, :101])
    assert not np.array_equal(paths.d[:, 101:], changed.d[:, 101:])


def test_batch_equals_single_paths(params, gains):
    batch, _, _ = simulate(params, gains, [1, 2])
    single, _, _ = simulate(params, gains, [2])
    assert np.allclose(batch.x[1], single.x[0])


def test_position_tracks_target_with_slight_basis_dampening(params, gains):
    paths, _, _ = simulate(params, gains, [config.PATH_SEED], n_steps=1000)
    diagnostics = path_diagnostics(params, paths, config.GAP_CLOSED_THRESHOLD)
    assert diagnostics["initial_abs_gap"] == 10.0
    assert diagnostics["time_to_close_gap"] < 0.5
    assert diagnostics["rms_gap_after_closing"] < 0.5 * diagnostics["initial_abs_gap"]
    assert diagnostics["corr_d_d0"] > 0.99
    assert diagnostics["crowded_level_initial"] == pytest.approx(0.0055)


def test_higher_staking_yield_raises_pnl(params, gains):
    low, dw, db = simulate(params, gains, [7])
    high = simulate_closed_loop(params._replace(r=0.08), gains, INITIAL, dw, db, 1e-3)
    assert np.all(high.x[0, 1:] > low.x[0, 1:])


def test_invalid_inputs(params, gains):
    with pytest.raises(ValueError):
        simulate_closed_loop(params, gains, INITIAL, np.zeros(5), np.zeros(5), 1e-3)
    with pytest.raises(ValueError):
        simulate_closed_loop(params, gains, INITIAL, np.zeros((1, 5)), np.zeros((1, 5)), 0.0)
    with pytest.raises(FloatingPointError), np.errstate(all="ignore"):
        simulate(params, gains, [1], n_steps=1000, dt=1.0)
    paths, _, _ = simulate(params, gains, [1], n_steps=1)
    with pytest.raises(ValueError):
        normalized_pnl(paths, 0.0)
    with pytest.raises(ValueError):
        replication_summary(np.array([0.1]))


def test_replication_summary_known_values():
    summary = replication_summary(np.array([-1.0, 1.0, 3.0]))
    assert summary["mean"] == pytest.approx(1.0)
    assert summary["std"] == pytest.approx(2.0)
    assert summary["fraction_positive"] == pytest.approx(2.0 / 3.0)
