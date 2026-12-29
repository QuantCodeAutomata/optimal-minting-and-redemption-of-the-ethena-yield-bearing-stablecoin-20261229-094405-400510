"""Coefficient system of the quadratic value function (paper Proposition 2, Remark 3)."""

import numpy as np
import pytest

from src import config, hjb
from src.model import validate_params


def state_grid() -> list[np.ndarray]:
    """Small grid of (d, n, z) states."""
    return np.meshgrid(
        np.linspace(-0.1, 0.1, 5), np.linspace(0, 200, 5), np.linspace(0, 200, 5), indexing="ij"
    )


def test_reported_feedback_coefficients(gains):
    assert gains.gamma_n == pytest.approx(config.PAPER_GAMMA_N, abs=5e-3)
    assert gains.gamma_d == pytest.approx(config.PAPER_GAMMA_D, abs=5e-3)
    assert gains.gamma_z == pytest.approx(config.PAPER_GAMMA_Z, abs=5e-3)
    assert gains.gamma_0 == pytest.approx(config.PAPER_GAMMA_0, abs=5e-3)
    assert gains.gamma_n < 0 < gains.gamma_z
    assert gains.gamma_n + gains.gamma_z == pytest.approx(0.002, abs=5e-4)


def test_solution_is_concave_and_solves_all_equations(params, solution):
    alpha, _ = solution
    assert alpha[0] < 0
    assert np.max(np.abs(hjb.coefficient_residuals(alpha, params))) < 1e-12


def test_ansatz_solves_the_hjb_equation(params, solution):
    alpha, _ = solution
    assert hjb.hjb_grid_check(params, alpha)["max_relative_residual"] < 1e-9
    assert hjb.control_identity_error(params, alpha, *state_grid()) < 1e-8
    assert hjb.cascade_identity_error(params, alpha) < 1e-10


def test_nd_equation_without_the_factor_does_not_solve_the_hjb_equation(params):
    roots = hjb.find_real_roots(params, draws=300, nd_form="printed")
    admissible = [alpha for alpha in roots if alpha[0] < 0]
    assert admissible
    for alpha in admissible:
        assert hjb.hjb_grid_check(params, alpha)["max_relative_residual"] > 1e-3
        assert abs(hjb.feedback_gains(params, alpha).gamma_d - config.PAPER_GAMMA_D) > 100


def test_only_one_real_root_is_admissible(params):
    roots = hjb.find_real_roots(params, draws=300)
    admissible = [alpha for alpha in roots if alpha[0] < 0]
    assert len(admissible) == 1
    assert np.allclose(admissible[0], hjb.solve_coefficients(params), rtol=1e-6, atol=1e-8)


def test_no_flow_feedback_solves(params):
    decoupled = params._replace(delta=0.0)
    alpha = hjb.solve_coefficients(decoupled)
    assert hjb.hjb_grid_check(decoupled, alpha)["max_relative_residual"] < 1e-9


def test_inadmissible_root_is_rejected(params):
    others = [alpha for alpha in hjb.find_real_roots(params, draws=300) if alpha[0] > 0]
    with pytest.raises(RuntimeError, match="inadmissible"):
        hjb.solve_coefficients(params, initial_guess=others[0])


def test_invalid_inputs_are_rejected(params):
    with pytest.raises(ValueError):
        validate_params(params._replace(lam=0.0))
    with pytest.raises(ValueError):
        validate_params(params._replace(eta=1.5))
    with pytest.raises(ValueError):
        hjb.solve_coefficients(params, initial_guess=np.zeros(3))
    with pytest.raises(ValueError):
        hjb.coefficient_residuals(np.zeros(10), params, nd_form="other")
