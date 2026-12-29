"""Integration tests of the three experiment workflows on their synthetic inputs."""

import json

import pytest

from exp import exp1_coefficients, exp2_monte_carlo, exp3_stationary


def test_coefficient_experiment(tmp_path):
    outcome = exp1_coefficients.run(results_dir=str(tmp_path), draws=200)
    assert set(outcome["comparison"]["verdict"]) == {"reproduced"}
    assert outcome["metrics"]["admissible_roots_found"] == 1
    saved = json.loads((tmp_path / "exp1_metrics.json").read_text())
    assert saved["max_abs_coefficient_residual"] < 1e-12
    for name in ("exp1_coefficients.csv", "exp1_comparison.csv", "exp1_roots.csv"):
        assert (tmp_path / name).stat().st_size > 0


def test_monte_carlo_experiment(tmp_path):
    outcome = exp2_monte_carlo.run(results_dir=str(tmp_path), replications=20)
    replications = outcome["metrics"]["replications"]
    assert replications["fraction_positive"] == 1.0
    assert replications["mean"] == pytest.approx(0.046, abs=0.008)
    assert 0 < replications["mean_at_half_horizon"] < replications["mean"]
    started = outcome["metrics"]["started_at_crowded_level"]
    assert started["time_average_d_mean"] < outcome["metrics"]["across_replications"]["time_average_d_mean"]
    assert (tmp_path / "figure1_sample_paths.png").stat().st_size > 0
    assert (tmp_path / "exp2_comparison.csv").stat().st_size > 0


def test_stationary_experiment(tmp_path):
    outcome = exp3_stationary.run(results_dir=str(tmp_path))
    assert set(outcome["comparison"]["verdict"]) == {"reproduced"}
    assert all(value < 0 for value in outcome["metrics"]["eigenvalues"])
    assert outcome["metrics"]["trading_rate_at_equilibrium"] == pytest.approx(0.0, abs=1e-8)
    assert (tmp_path / "figure2_stationary_marginals.png").stat().st_size > 0
