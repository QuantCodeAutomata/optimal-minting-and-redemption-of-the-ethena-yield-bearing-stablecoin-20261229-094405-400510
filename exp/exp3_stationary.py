"""Experiment 3: stationary distribution of the closed-loop system, equilibrium,
Lyapunov covariance, eigenvalue stability and 2D marginals (paper Sections 4 and 5.1,
Figure 2)."""

import numpy as np
import pandas as pd

from src import config, hjb, stationary
from src.evaluation import comparison_table, results_path, save_metrics, save_table
from src.model import table1_params, trading_rate
from src.plotting import plot_stationary_marginals


def paper_rows(
    point: dict[str, float], eigenvalues: np.ndarray, statistics: dict[str, float], beta: float
) -> list[tuple[str, float, float, float]]:
    """(metric, computed, paper, half_unit) rows for Sections 4, 5.1 and Figure 2."""
    rows = [
        ("N*", point["N"], config.PAPER_N_STAR, config.PAPER_N_STAR_HALF_UNIT),
        ("D*", point["D"], config.PAPER_D_STAR, 0.0),
    ]
    rows += [
        (f"eigenvalue {i + 1} of A", float(value), paper, half)
        for i, (value, paper, half) in enumerate(
            zip(eigenvalues, config.PAPER_EIGENVALUES, config.PAPER_EIGENVALUE_HALF_UNITS)
        )
    ]
    names = ("sigma_N", "sigma_D", "sigma_Z", "corr_ND", "corr_DZ", "corr_NZ")
    papers = (
        config.PAPER_SIGMA_N, config.PAPER_SIGMA_D, config.PAPER_SIGMA_Z,
        config.PAPER_CORR_ND, config.PAPER_CORR_DZ, config.PAPER_CORR_NZ,
    )
    halves = config.PAPER_SIGMA_HALF_UNITS + config.PAPER_CORR_HALF_UNITS
    rows += [(n, statistics[n], p, h) for n, p, h in zip(names, papers, halves)]
    rows += [
        ("sigma_E", statistics["sigma_E"], config.PAPER_SIGMA_E, config.PAPER_SIGMA_E_HALF_UNIT),
        ("corr_ED", statistics["corr_ED"], config.PAPER_CORR_ED, config.PAPER_CORR_ED_HALF_UNIT),
        ("beta * sigma_N", beta * statistics["sigma_N"], config.PAPER_BETA_SIGMA_N,
         config.PAPER_BETA_SIGMA_N_HALF_UNIT),
        ("sigma_N / sigma_E", statistics["sigma_N"] / statistics["sigma_E"],
         config.PAPER_SIGMA_N_OVER_SIGMA_E, config.PAPER_SIGMA_N_OVER_SIGMA_E_HALF_UNIT),
        ("slow time scale 1/|eigenvalue 3|", float(1.0 / abs(eigenvalues[-1])),
         config.PAPER_SLOW_TIME_SCALE, config.PAPER_SLOW_TIME_SCALE_HALF_UNIT),
    ]
    return rows


def save_matrix(matrix: np.ndarray, name: str, results_dir: str) -> None:
    """Write a 3x3 matrix in (N, D, Z) state order."""
    order = list(stationary.STATE_ORDER)
    table = pd.DataFrame(matrix, columns=order)
    table.insert(0, "state", order)
    save_table(table, name, results_dir)


def run(results_dir: str = config.RESULTS_DIR) -> dict:
    """Equilibrium, stability, stationary covariance, Figure 2 and comparison."""
    params = table1_params()
    _, gains = hjb.optimal_control(params)
    point = stationary.equilibrium(params, gains)
    drift = stationary.drift_matrix(params, gains)
    diffusion = stationary.noise_covariance(params)
    eigenvalues = np.linalg.eigvals(drift)
    if np.max(np.abs(eigenvalues.imag)) > 0.0:
        raise ValueError(f"unexpected complex eigenvalues: {eigenvalues}")
    eigenvalues = np.sort(eigenvalues.real)
    covariance = stationary.stationary_covariance(drift, diffusion)
    statistics = stationary.stationary_statistics(covariance)
    marginals = stationary.marginal_covariances(covariance)
    plot_stationary_marginals(
        marginals, results_path("figure2_stationary_marginals.png", results_dir)
    )

    comparison = comparison_table(paper_rows(point, eigenvalues, statistics, params.beta))
    lyapunov_error = np.abs(drift @ covariance + covariance @ drift.T + diffusion)
    metrics = {
        "equilibrium": point,
        "trading_rate_at_equilibrium": float(
            trading_rate(gains, point["D"], point["N"], point["Z"])
        ),
        "tracking_error_at_equilibrium": point["N"] - point["Z"],
        "eigenvalues": eigenvalues.tolist(),
        "lyapunov_max_abs_residual": float(lyapunov_error.max()),
        "statistics": statistics,
        "ellipse_half_widths_1_sigma": {
            name: np.sqrt(np.diag(sub)).tolist() for name, sub in marginals.items()
        },
    }
    save_table(comparison, "exp3_comparison.csv", results_dir)
    save_matrix(covariance, "exp3_covariance.csv", results_dir)
    save_matrix(drift, "exp3_drift_matrix.csv", results_dir)
    save_metrics(metrics, "exp3_metrics.json", results_dir)

    print(comparison.to_string(index=False))
    print(metrics)
    return {"comparison": comparison, "covariance": covariance, "metrics": metrics}


if __name__ == "__main__":
    run()
