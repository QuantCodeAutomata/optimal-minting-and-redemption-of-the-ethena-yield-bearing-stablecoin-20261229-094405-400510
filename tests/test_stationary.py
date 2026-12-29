"""Equilibrium, stability and stationary covariance (paper Sections 4 and 5.1)."""

import numpy as np
import pytest

from src import stationary
from src.model import basis_drift, target_drift, trading_rate


def closed_loop_drift(params, gains, state):
    """Drift of (N, D, Z) from the model equations."""
    n, d, z = state
    gamma = trading_rate(gains, d, n, z)
    return np.array([gamma, basis_drift(params, d, n, gamma), target_drift(params, d)])


def test_equilibrium_has_zero_drift(params, gains):
    point = stationary.equilibrium(params, gains)
    assert point["D"] == pytest.approx(-2.0)
    assert point["N"] == pytest.approx(40_200.0)
    drift = closed_loop_drift(params, gains, [point["N"], point["D"], point["Z"]])
    assert np.allclose(drift, 0.0, atol=1e-8)


def test_drift_matrix_is_the_jacobian(params, gains):
    base = np.array([90.0, 0.01, 100.0])
    jacobian = np.column_stack(
        [
            closed_loop_drift(params, gains, base + unit)
            - closed_loop_drift(params, gains, base)
            for unit in np.eye(3)
        ]
    )
    assert np.allclose(jacobian, stationary.drift_matrix(params, gains))


def test_stability_and_lyapunov_equation(params, gains):
    drift = stationary.drift_matrix(params, gains)
    eigenvalues = np.sort(np.linalg.eigvals(drift).real)
    assert np.all(eigenvalues < 0)
    assert eigenvalues == pytest.approx([-14.13, -2.0, -2.5e-5], rel=1e-2)
    diffusion = stationary.noise_covariance(params)
    covariance = stationary.stationary_covariance(drift, diffusion)
    residual = drift @ covariance + covariance @ drift.T + diffusion
    assert np.max(np.abs(residual)) < 1e-6
    assert np.all(np.linalg.eigvalsh(covariance) > -1e-6)


def test_lyapunov_known_answer():
    drift = np.diag([-1.0, -2.0, -4.0])
    covariance = stationary.stationary_covariance(drift, np.eye(3))
    assert np.allclose(covariance, np.diag([0.5, 0.25, 0.125]))


def test_reported_stationary_statistics(params, gains):
    covariance = stationary.stationary_covariance(
        stationary.drift_matrix(params, gains), stationary.noise_covariance(params)
    )
    statistics = stationary.stationary_statistics(covariance)
    assert statistics["sigma_N"] == pytest.approx(706.93, rel=1e-4)
    assert statistics["sigma_D"] == pytest.approx(0.0367, rel=2e-3)
    assert statistics["sigma_Z"] == pytest.approx(707.28, rel=1e-4)
    assert statistics["corr_ND"] < -0.96 and statistics["corr_DZ"] < -0.96
    assert statistics["corr_NZ"] > 0.999999
    assert statistics["sigma_E"] == pytest.approx(1.01, abs=5e-3)
    assert statistics["corr_ED"] == pytest.approx(0.36, abs=5e-3)
    marginals = stationary.marginal_covariances(covariance)
    assert marginals["ED"][0, 0] == pytest.approx(statistics["sigma_E"] ** 2, rel=1e-6)


def test_unstable_matrix_and_missing_equilibrium(params, gains):
    with pytest.raises(ValueError):
        stationary.stationary_covariance(np.eye(3), np.eye(3))
    with pytest.raises(ValueError):
        stationary.equilibrium(params._replace(delta=0.0), gains)


def test_noise_correlation(params):
    diffusion = stationary.noise_covariance(params._replace(eta=0.5))
    assert diffusion[1, 2] == pytest.approx(0.5 * params.c * params.sigma)
    assert stationary.noise_covariance(params)[1, 2] == 0.0


def test_mahalanobis_with_singular_covariance():
    covariance = np.array([[1.0, 1.0], [1.0, 1.0]])
    distances = stationary.mahalanobis(np.array([[1.0, 1.0], [0.0, 0.0]]), covariance)
    assert distances == pytest.approx([1.0, 0.0])
