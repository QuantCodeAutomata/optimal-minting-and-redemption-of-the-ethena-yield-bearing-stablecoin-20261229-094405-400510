"""Euler-Maruyama simulation of the closed-loop system (paper Section 5)."""

from typing import NamedTuple

import numpy as np

from src.model import (
    FeedbackGains,
    ModelParams,
    basis_drift,
    target_drift,
    trading_rate,
    wealth_drift,
)


class Paths(NamedTuple):
    """Simulated states, each of shape ``(n_paths, n_steps + 1)``."""

    t: np.ndarray  # time grid, shape (n_steps + 1,)
    d: np.ndarray  # controlled basis D
    n: np.ndarray  # position N
    z: np.ndarray  # target position Z
    x: np.ndarray  # wealth X
    d0: np.ndarray  # companion basis without the control's permanent impact


def simulate_closed_loop(
    params: ModelParams,
    gains: FeedbackGains,
    initial_state: tuple[float, float, float, float],
    dw: np.ndarray,
    db: np.ndarray,
    dt: float,
) -> Paths:
    """Explicit Euler-Maruyama discretization under the feedback control.

    Every increment from t to t + dt uses the states and the control at t.
    The companion basis D^0 shares the increments of W and drops the control
    from its drift, keeping the crowding term of the controlled position N.

    Parameters
    ----------
    initial_state: ``(D_0, N_0, Z_0, X_0)``.
    dw, db: Brownian increments of shape ``(n_paths, n_steps)``.
    dt: time step.
    """
    if dw.ndim != 2 or dw.shape != db.shape:
        raise ValueError("dw and db must be 2-D arrays of the same shape")
    if dt <= 0.0:
        raise ValueError("dt must be positive")
    n_paths, n_steps = dw.shape
    d, n, z, x, d0 = (np.empty((n_paths, n_steps + 1)) for _ in range(5))
    d[:, 0], n[:, 0], z[:, 0], x[:, 0] = initial_state
    d0[:, 0] = initial_state[0]

    for k in range(n_steps):
        gamma = trading_rate(gains, d[:, k], n[:, k], z[:, k])
        noise_d = params.c * dw[:, k]
        n[:, k + 1] = n[:, k] + gamma * dt
        d[:, k + 1] = d[:, k] + basis_drift(params, d[:, k], n[:, k], gamma) * dt + noise_d
        d0[:, k + 1] = d0[:, k] + basis_drift(params, d0[:, k], n[:, k], 0.0) * dt + noise_d
        z[:, k + 1] = z[:, k] + target_drift(params, d[:, k]) * dt + params.sigma * db[:, k]
        x[:, k + 1] = (
            x[:, k]
            + wealth_drift(params, d[:, k], n[:, k], gamma) * dt
            - n[:, k] * noise_d
        )

    if not np.all(np.isfinite(x)) or not np.all(np.isfinite(n)):
        raise FloatingPointError("simulation diverged; the time step is too large")
    return Paths(t=dt * np.arange(n_steps + 1), d=d, n=n, z=z, x=x, d0=d0)


def normalized_pnl(paths: Paths, spot_price: float) -> np.ndarray:
    """P&L per unit of ETH held, X / (S N)."""
    if spot_price <= 0.0 or np.any(paths.n <= 0.0):
        raise ValueError("normalization requires a positive spot price and position")
    return paths.x / (spot_price * paths.n)


def path_diagnostics(
    params: ModelParams, paths: Paths, gap_threshold: float, index: int = 0
) -> dict[str, float]:
    """Summary statistics of one path: impact dampening, tracking and basis level."""
    d, d0, n, z = paths.d[index], paths.d0[index], paths.n[index], paths.z[index]
    gap = np.abs(n - z)
    closed = np.flatnonzero(gap < gap_threshold)
    if closed.size == 0:
        raise ValueError("the tracking gap never falls below the threshold")
    first = int(closed[0])
    crowded = params.m - params.beta * n
    return {
        "max_abs_d_minus_d0": float(np.max(np.abs(d - d0))),
        "std_d": float(np.std(d)),
        "corr_d_d0": float(np.corrcoef(d, d0)[0, 1]),
        "initial_abs_gap": float(gap[0]),
        "time_to_close_gap": float(paths.t[first]),
        "rms_gap_after_closing": float(np.sqrt(np.mean((n[first:] - z[first:]) ** 2))),
        "max_abs_gap_after_closing": float(gap[first:].max()),
        "corr_n_z_after_closing": float(np.corrcoef(n[first:], z[first:])[0, 1]),
        "std_z": float(np.std(z)),
        "crowded_level_mean": float(crowded.mean()),
        "crowded_level_initial": float(crowded[0]),
        "mean_d": float(d.mean()),
        "mean_d0": float(d0.mean()),
    }


def replication_summary(terminal_pnl: np.ndarray) -> dict[str, float]:
    """Cross-replication statistics of the terminal normalized P&L."""
    values = np.asarray(terminal_pnl, float)
    if values.ndim != 1 or values.size < 2:
        raise ValueError("at least two replications are required")
    return {
        "replications": int(values.size),
        "fraction_positive": float(np.mean(values > 0.0)),
        "mean": float(values.mean()),
        "std": float(values.std(ddof=1)),
        "min": float(values.min()),
        "max": float(values.max()),
        "standard_error_of_mean": float(values.std(ddof=1) / np.sqrt(values.size)),
    }
