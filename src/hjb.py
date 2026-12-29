"""Quadratic value function of the reduced HJB equation (paper Proposition 2, Remark 3).

V(d, n, z) = a1 n^2 + a2 n d + a3 n z + a4 n + a5 d^2 + a6 d z + a7 d
             + a8 z^2 + a9 z + a10

Custom implementation: the ten monomial equations of the reduced HJB equation
(paper eq. 8) are solved jointly with the Newton-type method of
``scipy.optimize.root`` (MINPACK hybrid Powell).
"""

import numpy as np
from scipy.optimize import root

from src import config
from src.model import FeedbackGains, ModelParams, trading_rate, validate_params

N_COEFFICIENTS = 10

# Form of the n*d equation (Block III). "collected" collects the n*d monomial of
# eq. (8), whose control term is gamma_N (a2 - 2 mu a5); "printed" uses gamma_N
# alone, as in eq. (18).
ND_FORMS = ("collected", "printed")


def feedback_gains(params: ModelParams, alpha: np.ndarray) -> FeedbackGains:
    """Feedback coefficients implied by the value-function coefficients ``alpha``."""
    a1, a2, a3, a4, a5, a6, a7 = alpha[:7]
    two_lam = 2.0 * params.lam
    return FeedbackGains(
        gamma_n=float((params.mu * (1.0 - a2) + 2.0 * a1) / two_lam),
        gamma_d=float((a2 - 2.0 * params.mu * a5) / two_lam),
        gamma_z=float((a3 - params.mu * a6) / two_lam),
        gamma_0=float((a4 - params.mu * a7) / two_lam),
    )


def coefficient_residuals(
    alpha: np.ndarray, params: ModelParams, nd_form: str = "collected"
) -> np.ndarray:
    """Residuals of the ten coefficient equations.

    Order: n^2, d^2, nd, nz, dz, n, d, z, z^2 and constant monomials.
    """
    if nd_form not in ND_FORMS:
        raise ValueError(f"nd_form must be one of {ND_FORMS}, got {nd_form!r}")
    a1, a2, a3, a4, a5, a6, a7, a8, a9, a10 = alpha
    rho, chi, m, c, q, r, mu, lam, phi, beta, nu, delta, sigma, eta = params
    gamma_n, gamma_d, _, gamma_0 = feedback_gains(params, alpha)
    c_z = a3 - mu * a6  # 2 lambda gamma_Z
    c_0 = a4 - mu * a7  # 2 lambda gamma_0

    nd_control = gamma_n * (a2 - 2.0 * mu * a5) if nd_form == "collected" else gamma_n
    return np.array(
        [
            # n^2
            4.0 * a1**2
            + (4.0 * mu * (1.0 - a2) - 4.0 * lam * rho) * a1
            + mu**2 * (1.0 - a2) ** 2
            - 4.0 * lam * (phi - chi * beta * (1.0 - a2)),
            # d^2
            (rho + 2.0 * chi) * a5 - delta * a6 - (a2 - 2.0 * mu * a5) ** 2 / (4.0 * lam),
            # nd
            (rho + chi) * a2 - ((q + chi) + nd_control - 2.0 * chi * beta * a5 + delta * a3),
            # nz
            (rho - gamma_n) * a3 + (gamma_n * mu + chi * beta) * a6 - 2.0 * phi,
            # dz
            -gamma_d * a3 + (rho + chi + gamma_d * mu) * a6 - 2.0 * delta * a8,
            # n
            rho * a4 + chi * beta * a7 - gamma_n * c_0 - (r + chi * m * (a2 - 1.0) + nu * a3),
            # d
            (rho + chi) * a7 - gamma_d * c_0 - delta * a9 - nu * a6 - 2.0 * chi * m * a5,
            # z
            rho * a9 - (chi * m * a6 + c_z * c_0 / (2.0 * lam) + 2.0 * nu * a8),
            # z^2
            rho * a8 - (-phi + c_z**2 / (4.0 * lam)),
            # constant
            rho * a10
            - (
                chi * m * a7
                + lam * gamma_0**2
                + c**2 * a5
                + sigma**2 * a8
                + eta * c * sigma * a6
                + nu * a9
            ),
        ]
    )


def default_initial_guess() -> np.ndarray:
    """Starting point of the Newton-type iteration."""
    alpha0 = np.zeros(N_COEFFICIENTS)
    alpha0[0] = config.INITIAL_ALPHA1
    alpha0[1] = config.INITIAL_ALPHA2
    return alpha0


def _solve_from(params: ModelParams, alpha0: np.ndarray, nd_form: str) -> np.ndarray | None:
    """One Newton-type solve; return the root, or ``None`` if the residuals stay large."""
    solution = root(
        coefficient_residuals,
        alpha0,
        args=(params, nd_form),
        method="hybr",
        options={"xtol": config.SOLVER_XTOL},
    )
    residual = np.max(np.abs(coefficient_residuals(solution.x, params, nd_form)))
    # The residual, not solution.success, decides: hybr reports "no progress" when
    # the step tolerance is below what double precision allows at a converged root.
    return solution.x if residual < config.SOLVER_RESIDUAL_TOL else None


def solve_coefficients(
    params: ModelParams,
    initial_guess: np.ndarray | None = None,
    nd_form: str = "collected",
) -> np.ndarray:
    """Solve for the admissible coefficient vector (a1 < 0, concavity in n).

    Raises ``RuntimeError`` if the iteration does not converge or converges to a
    root that violates the concavity condition.
    """
    validate_params(params)
    alpha0 = default_initial_guess() if initial_guess is None else np.asarray(initial_guess, float)
    if alpha0.shape != (N_COEFFICIENTS,):
        raise ValueError(f"initial_guess must have shape ({N_COEFFICIENTS},)")
    alpha = _solve_from(params, alpha0, nd_form)
    if alpha is None:
        raise RuntimeError(f"Newton-type solve did not converge (nd_form={nd_form})")
    if alpha[0] >= 0.0:
        raise RuntimeError(f"converged to an inadmissible root with a1 = {alpha[0]:.6g} >= 0")
    return alpha


def optimal_control(params: ModelParams) -> tuple[np.ndarray, FeedbackGains]:
    """Value-function coefficients and feedback gains of the optimal control."""
    alpha = solve_coefficients(params)
    return alpha, feedback_gains(params, alpha)


def cascade_identity_error(params: ModelParams, alpha: np.ndarray) -> float:
    """Gap in the reduction of Blocks II and IV to a scalar equation in a8 (Remark 3).

    Cramer's rule on the nz and dz equations gives
    C_Z = [2 phi (rho+chi) - 2 delta a8 (mu rho + chi beta)] / Delta_II.
    """
    gains = feedback_gains(params, alpha)
    determinant = (params.rho - gains.gamma_n) * (
        params.rho + params.chi + gains.gamma_d * params.mu
    ) + gains.gamma_d * (gains.gamma_n * params.mu + params.chi * params.beta)
    c_z = (
        2.0 * params.phi * (params.rho + params.chi)
        - 2.0 * params.delta * alpha[7] * (params.mu * params.rho + params.chi * params.beta)
    ) / determinant
    return float(abs(c_z - 2.0 * params.lam * gains.gamma_z))


def find_real_roots(
    params: ModelParams,
    draws: int = config.MULTISTART_DRAWS,
    seed: int = config.MULTISTART_SEED,
    nd_form: str = "collected",
) -> list[np.ndarray]:
    """Distinct real roots of the coefficient system found from random starting points."""
    validate_params(params)
    rng = np.random.default_rng(seed)
    span = config.MULTISTART_LOG10_RANGE
    roots: list[np.ndarray] = []
    for _ in range(draws):
        alpha0 = rng.standard_normal(N_COEFFICIENTS) * 10.0 ** rng.uniform(
            -span, span, N_COEFFICIENTS
        )
        alpha = _solve_from(params, alpha0, nd_form)
        if alpha is None:
            continue
        if not any(np.allclose(alpha, known, rtol=1e-5, atol=1e-7) for known in roots):
            roots.append(alpha)
    return roots


def value_function(alpha: np.ndarray, d: np.ndarray, n: np.ndarray, z: np.ndarray) -> np.ndarray:
    """Quadratic ansatz V(d, n, z)."""
    a1, a2, a3, a4, a5, a6, a7, a8, a9, a10 = alpha
    return (
        a1 * n**2 + a2 * n * d + a3 * n * z + a4 * n + a5 * d**2
        + a6 * d * z + a7 * d + a8 * z**2 + a9 * z + a10
    )


def hjb_residual(
    params: ModelParams, alpha: np.ndarray, d: np.ndarray, n: np.ndarray, z: np.ndarray
) -> np.ndarray:
    """Right-hand side minus left-hand side of the reduced HJB equation (paper eq. 8).

    Evaluated from the derivatives of the ansatz, independently of the ten
    monomial equations.
    """
    a1, a2, a3, a4, a5, a6, a7, a8, a9, _ = alpha
    v_d = a2 * n + 2.0 * a5 * d + a6 * z + a7
    v_n = 2.0 * a1 * n + a2 * d + a3 * z + a4
    v_z = a3 * n + a6 * d + 2.0 * a8 * z + a9
    big_phi = params.mu * n - params.mu * v_d + v_n  # equals 2 lambda gamma*
    rhs = (
        ((params.q + params.chi) * d - params.chi * params.m
         + params.chi * params.beta * n + params.r) * n
        - params.phi * (n - z) ** 2
        + big_phi**2 / (4.0 * params.lam)
        - params.chi * (d - params.m + params.beta * n) * v_d
        + (params.nu + params.delta * d) * v_z
        + 0.5 * params.c**2 * (2.0 * a5)
        + 0.5 * params.sigma**2 * (2.0 * a8)
        + params.eta * params.c * params.sigma * a6
    )
    return rhs - params.rho * value_function(alpha, d, n, z)


def hjb_grid_check(params: ModelParams, alpha: np.ndarray) -> dict[str, float]:
    """Largest HJB residual on a state grid, absolute and relative to |rho V| + 1."""
    d, n, z = np.meshgrid(
        np.linspace(*config.HJB_GRID_D, config.HJB_GRID_POINTS),
        np.linspace(*config.HJB_GRID_N, config.HJB_GRID_POINTS),
        np.linspace(*config.HJB_GRID_Z, config.HJB_GRID_POINTS),
        indexing="ij",
    )
    residual = np.abs(hjb_residual(params, alpha, d, n, z))
    scale = np.abs(params.rho * value_function(alpha, d, n, z)) + 1.0
    return {
        "max_abs_residual": float(residual.max()),
        "max_relative_residual": float((residual / scale).max()),
        "grid_size": int(residual.size),
    }


def control_identity_error(
    params: ModelParams, alpha: np.ndarray, d: np.ndarray, n: np.ndarray, z: np.ndarray
) -> float:
    """Largest gap between Phi / (2 lambda) and the linear feedback rule."""
    a1, a2, a3, a4, a5, a6, a7 = alpha[:7]
    v_d = a2 * n + 2.0 * a5 * d + a6 * z + a7
    v_n = 2.0 * a1 * n + a2 * d + a3 * z + a4
    from_value = (params.mu * n - params.mu * v_d + v_n) / (2.0 * params.lam)
    from_rule = trading_rate(feedback_gains(params, alpha), d, n, z)
    return float(np.max(np.abs(from_value - from_rule)))
