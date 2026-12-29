"""Experiment 1: numerical solution of the ten-coefficient HJB cascade and the
optimal feedback control coefficients (paper Proposition 2, Remark 3, Section 5)."""

import numpy as np
import pandas as pd

from src import config, hjb
from src.evaluation import comparison_table, save_metrics, save_table
from src.model import ModelParams, table1_params
from src.stationary import drift_matrix


def root_table(params: ModelParams, draws: int) -> pd.DataFrame:
    """Real roots found for both forms of the n*d equation, with admissibility flags."""
    rows = []
    for nd_form in hjb.ND_FORMS:
        for alpha in hjb.find_real_roots(params, draws=draws, nd_form=nd_form):
            gains = hjb.feedback_gains(params, alpha)
            max_real = float(np.max(np.linalg.eigvals(drift_matrix(params, gains)).real))
            rows.append(
                {
                    "nd_form": nd_form,
                    "alpha_1": alpha[0],
                    "concave_in_n": bool(alpha[0] < 0.0),
                    **gains._asdict(),
                    "max_real_eigenvalue": max_real,
                    "stable": bool(max_real < 0.0),
                }
            )
    return pd.DataFrame(rows).sort_values(["nd_form", "alpha_1"], ignore_index=True)


def run(results_dir: str = config.RESULTS_DIR, draws: int = config.MULTISTART_DRAWS) -> dict:
    """Solve the coefficient system, validate it and compare with the paper."""
    params = table1_params()
    alpha, gains = hjb.optimal_control(params)

    half = config.PAPER_GAMMA_HALF_UNIT
    comparison = comparison_table(
        [
            ("gamma_N", gains.gamma_n, config.PAPER_GAMMA_N, half),
            ("gamma_D", gains.gamma_d, config.PAPER_GAMMA_D, half),
            ("gamma_Z", gains.gamma_z, config.PAPER_GAMMA_Z, half),
            ("gamma_0", gains.gamma_0, config.PAPER_GAMMA_0, half),
            (
                "gamma_N + gamma_Z",
                gains.gamma_n + gains.gamma_z,
                config.PAPER_GAMMA_RESIDUAL,
                config.PAPER_GAMMA_RESIDUAL_HALF_UNIT,
            ),
        ]
    )
    roots = root_table(params, draws)
    collected = roots[roots["nd_form"] == "collected"]

    state_grid = np.meshgrid(
        np.linspace(*config.HJB_GRID_D, config.HJB_GRID_POINTS),
        np.linspace(*config.HJB_GRID_N, config.HJB_GRID_POINTS),
        np.linspace(*config.HJB_GRID_Z, config.HJB_GRID_POINTS),
        indexing="ij",
    )
    metrics = {
        "max_abs_coefficient_residual": float(
            np.max(np.abs(hjb.coefficient_residuals(alpha, params)))
        ),
        "hjb_grid_check": hjb.hjb_grid_check(params, alpha),
        "control_identity_max_error": hjb.control_identity_error(params, alpha, *state_grid),
        "cascade_identity_error": hjb.cascade_identity_error(params, alpha),
        "alpha_1": float(alpha[0]),
        "multistart_draws": draws,
        "real_roots_found": int(len(collected)),
        "admissible_roots_found": int(collected["concave_in_n"].sum()),
    }

    coefficients = pd.DataFrame(
        {"coefficient": [f"alpha_{i}" for i in range(1, hjb.N_COEFFICIENTS + 1)], "value": alpha}
    )
    save_table(coefficients, "exp1_coefficients.csv", results_dir)
    save_table(comparison, "exp1_comparison.csv", results_dir)
    save_table(roots, "exp1_roots.csv", results_dir)
    save_metrics(metrics, "exp1_metrics.json", results_dir)

    print(comparison.to_string(index=False))
    print(roots.to_string(index=False))
    print(metrics)
    return {"alpha": alpha, "gains": gains, "comparison": comparison,
            "roots": roots, "metrics": metrics}


if __name__ == "__main__":
    run()
