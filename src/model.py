"""Model parameters, feedback gains and controlled drifts (paper Sections 2-4)."""

from typing import NamedTuple

import numpy as np

from src import config


class ModelParams(NamedTuple):
    """Structural parameters of the controlled system, named as in Table 1."""

    rho: float
    chi: float
    m: float
    c: float
    q: float
    r: float
    mu: float
    lam: float
    phi: float
    beta: float
    nu: float
    delta: float
    sigma: float
    eta: float


class FeedbackGains(NamedTuple):
    """Coefficients of gamma* = gamma_n N + gamma_d D + gamma_z Z + gamma_0."""

    gamma_n: float
    gamma_d: float
    gamma_z: float
    gamma_0: float


def table1_params() -> ModelParams:
    """Return the parameters of paper Table 1."""
    params = ModelParams(
        rho=config.RHO, chi=config.CHI, m=config.M, c=config.C, q=config.Q,
        r=config.R, mu=config.MU, lam=config.LAM, phi=config.PHI,
        beta=config.BETA, nu=config.NU, delta=config.DELTA,
        sigma=config.SIGMA, eta=config.ETA,
    )
    validate_params(params)
    return params


def validate_params(params: ModelParams) -> None:
    """Raise ``ValueError`` if a parameter is outside the domain of the model."""
    if not all(np.isfinite(value) for value in params):
        raise ValueError(f"parameters must be finite: {params}")
    if min(params.rho, params.chi, params.lam, params.phi) <= 0.0:
        raise ValueError("rho, chi, lambda and phi must be positive")
    if min(params.c, params.sigma, params.mu, params.beta, params.delta) < 0.0:
        raise ValueError("c, sigma, mu, beta and delta must be non-negative")
    if not -1.0 <= params.eta <= 1.0:
        raise ValueError("eta must lie in [-1, 1]")


def trading_rate(
    gains: FeedbackGains,
    d: np.ndarray | float,
    n: np.ndarray | float,
    z: np.ndarray | float,
) -> np.ndarray | float:
    """Optimal trading rate gamma* in feedback form (paper eq. 12)."""
    return gains.gamma_n * n + gains.gamma_d * d + gains.gamma_z * z + gains.gamma_0


def basis_drift(
    params: ModelParams,
    d: np.ndarray | float,
    n: np.ndarray | float,
    gamma: np.ndarray | float,
) -> np.ndarray | float:
    """Drift of the basis, -chi (D - m + beta N) - mu gamma."""
    return -params.chi * (d - params.m + params.beta * n) - params.mu * gamma


def target_drift(params: ModelParams, d: np.ndarray | float) -> np.ndarray | float:
    """Drift of the target position, nu + delta D."""
    return params.nu + params.delta * d


def wealth_drift(
    params: ModelParams,
    d: np.ndarray | float,
    n: np.ndarray | float,
    gamma: np.ndarray | float,
) -> np.ndarray | float:
    """Drift of wealth, [(q+chi) D - chi m + chi beta N + r + mu gamma] N - lambda gamma^2."""
    carry = (
        (params.q + params.chi) * d
        - params.chi * params.m
        + params.chi * params.beta * n
        + params.r
        + params.mu * gamma
    )
    return carry * n - params.lam * gamma**2
