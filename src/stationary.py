"""Equilibrium and stationary Gaussian law of the closed loop (paper Sections 4 and 5.1)."""

import numpy as np
from scipy.linalg import solve_continuous_lyapunov

from src.model import FeedbackGains, ModelParams

STATE_ORDER = ("N", "D", "Z")


def equilibrium(params: ModelParams, gains: FeedbackGains) -> dict[str, float]:
    """Equilibrium (N*, D*, Z*) of the mean closed-loop dynamics."""
    if params.delta <= 0.0 or params.beta <= 0.0 or gains.gamma_z == 0.0:
        raise ValueError("an equilibrium requires delta > 0, beta > 0 and gamma_Z != 0")
    d_star = -params.nu / params.delta
    n_star = (params.m + params.nu / params.delta) / params.beta
    z_star = -(gains.gamma_n * n_star + gains.gamma_d * d_star + gains.gamma_0) / gains.gamma_z
    return {"N": n_star, "D": d_star, "Z": z_star}


def drift_matrix(params: ModelParams, gains: FeedbackGains) -> np.ndarray:
    """Matrix A of the deviation dynamics, state order (N, D, Z)."""
    return np.array(
        [
            [gains.gamma_n, gains.gamma_d, gains.gamma_z],
            [
                -(params.chi * params.beta + params.mu * gains.gamma_n),
                -(params.chi + params.mu * gains.gamma_d),
                -params.mu * gains.gamma_z,
            ],
            [0.0, params.delta, 0.0],
        ]
    )


def noise_covariance(params: ModelParams) -> np.ndarray:
    """Diffusion covariance C R C^T with R the correlation matrix of (W, B)."""
    noise = np.array([[0.0, 0.0], [params.c, 0.0], [0.0, params.sigma]])
    correlation = np.array([[1.0, params.eta], [params.eta, 1.0]])
    return noise @ correlation @ noise.T


def stationary_covariance(drift: np.ndarray, diffusion: np.ndarray) -> np.ndarray:
    """Solve A Sigma + Sigma A^T + C R C^T = 0 (paper eq. 32) for a stable A."""
    if np.max(np.linalg.eigvals(drift).real) >= 0.0:
        raise ValueError("A is not stable; no stationary distribution exists")
    # scipy solves A X + X A^H = Q.
    covariance = solve_continuous_lyapunov(drift, -diffusion)
    return 0.5 * (covariance + covariance.T)


def stationary_statistics(covariance: np.ndarray) -> dict[str, float]:
    """Standard deviations, correlations and tracking-error moments (state order N, D, Z)."""
    std = np.sqrt(np.diag(covariance))
    corr = covariance / np.outer(std, std)
    e_weights = np.array([1.0, 0.0, -1.0])  # E = N - Z
    d_weights = np.array([0.0, 1.0, 0.0])
    sigma_e = float(np.sqrt(e_weights @ covariance @ e_weights))
    return {
        "sigma_N": float(std[0]),
        "sigma_D": float(std[1]),
        "sigma_Z": float(std[2]),
        "corr_ND": float(corr[0, 1]),
        "corr_DZ": float(corr[1, 2]),
        "corr_NZ": float(corr[0, 2]),
        "sigma_E": sigma_e,
        "corr_ED": float(e_weights @ covariance @ d_weights / (sigma_e * std[1])),
    }


def marginal_covariances(covariance: np.ndarray) -> dict[str, np.ndarray]:
    """2x2 covariances of the pairs (N, D), (D, Z) and (E, D) shown in Figure 2."""
    projections = {
        "ND": np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]),
        "DZ": np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]),
        "ED": np.array([[1.0, 0.0, -1.0], [0.0, 1.0, 0.0]]),
    }
    return {name: p @ covariance @ p.T for name, p in projections.items()}


def mahalanobis(points: np.ndarray, covariance: np.ndarray) -> np.ndarray:
    """Distances sqrt(x^T Sigma^+ x) for points of shape (..., 2), Moore-Penrose inverse."""
    precision = np.linalg.pinv(covariance)
    squared = np.einsum("...i,ij,...j->...", points, precision, points)
    return np.sqrt(np.clip(squared, 0.0, None))
