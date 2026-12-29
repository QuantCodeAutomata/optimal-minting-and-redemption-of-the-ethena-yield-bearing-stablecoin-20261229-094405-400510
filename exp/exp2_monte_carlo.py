"""Experiment 2: Monte Carlo simulation of the closed-loop system under the optimal
control (paper Section 5, Figure 1)."""

import numpy as np
import pandas as pd

from data.generate_synthetic import brownian_increments
from src import config, hjb
from src.evaluation import comparison_table, results_path, save_metrics, save_table
from src.model import table1_params
from src.plotting import plot_sample_paths
from src.simulation import (
    Paths,
    normalized_pnl,
    path_diagnostics,
    replication_summary,
    simulate_closed_loop,
)


def simulate(seeds: list, n_steps: int, d0: float = config.D0) -> Paths:
    """Closed-loop paths from the Section 5 initial state, one path per seed.

    ``d0`` overrides the initial basis D_0.
    """
    params = table1_params()
    _, gains = hjb.optimal_control(params)
    dw, db = brownian_increments(seeds, n_steps, config.DT, params.eta)
    initial_state = (d0, config.N0, config.Z0, config.X0)
    return simulate_closed_loop(params, gains, initial_state, dw, db, config.DT)


def replication_tracking(paths: Paths) -> dict[str, float]:
    """Basis and tracking diagnostics aggregated over the replications."""
    params = table1_params()
    stats = pd.DataFrame(
        [
            path_diagnostics(params, paths, config.GAP_CLOSED_THRESHOLD, i)
            for i in range(paths.n.shape[0])
        ]
    )
    return {
        "max_abs_d_minus_d0_worst": float(stats["max_abs_d_minus_d0"].max()),
        "corr_d_d0_min": float(stats["corr_d_d0"].min()),
        "time_to_close_gap_median": float(stats["time_to_close_gap"].median()),
        "time_to_close_gap_max": float(stats["time_to_close_gap"].max()),
        "rms_gap_after_closing_mean": float(stats["rms_gap_after_closing"].mean()),
        "max_abs_gap_after_closing_worst": float(stats["max_abs_gap_after_closing"].max()),
        "time_average_d_mean": float(stats["mean_d"].mean()),
        "time_average_d_std": float(stats["mean_d"].std()),
        "time_average_d0_mean": float(stats["mean_d0"].mean()),
        "time_average_crowded_level_mean": float(stats["crowded_level_mean"].mean()),
    }


def run(
    results_dir: str = config.RESULTS_DIR, replications: int = config.N_REPLICATIONS
) -> dict:
    """Single path (Figure 1), replication study and comparison with the paper."""
    params = table1_params()
    _, gains = hjb.optimal_control(params)
    n_steps = round(config.HORIZON / config.DT)

    path = simulate([config.PATH_SEED], n_steps)
    plot_sample_paths(
        path,
        params.m - params.beta * path.n[0],
        config.SPOT_PRICE,
        results_path("figure1_sample_paths.png", results_dir),
    )
    diagnostics = path_diagnostics(params, path, config.GAP_CLOSED_THRESHOLD)
    diagnostics["terminal_normalized_pnl"] = float(
        normalized_pnl(path, config.SPOT_PRICE)[0, -1]
    )

    seeds = np.random.SeedSequence(config.REPLICATION_SEED).spawn(replications)
    paths = simulate(seeds, n_steps)
    across = replication_tracking(paths)
    centred = simulate(seeds, n_steps, d0=config.D0_TRANSIENT_CHECK)
    pnl = normalized_pnl(paths, config.SPOT_PRICE)
    summary = replication_summary(pnl[:, -1])
    summary["mean_at_half_horizon"] = float(pnl[:, n_steps // 2].mean())

    comparison = comparison_table(
        [
            ("fraction of replications with positive P&L", summary["fraction_positive"],
             config.PAPER_PNL_FRACTION_POSITIVE, 0.0),
            ("mean of X_T/(S N_T)", summary["mean"], config.PAPER_PNL_MEAN,
             config.PAPER_PNL_MEAN_HALF_UNIT),
            ("std of X_T/(S N_T)", summary["std"], config.PAPER_PNL_STD,
             config.PAPER_PNL_STD_HALF_UNIT),
            ("crowded level m - beta N_0", diagnostics["crowded_level_initial"],
             config.PAPER_CROWDED_LEVEL, config.PAPER_CROWDED_LEVEL_HALF_UNIT),
            ("time average of m - beta N_t (Figure 1 path)", diagnostics["crowded_level_mean"],
             config.PAPER_CROWDED_LEVEL, config.PAPER_CROWDED_LEVEL_HALF_UNIT),
            ("time average of D_t (mean over replications)", across["time_average_d_mean"],
             config.PAPER_CROWDED_LEVEL, config.PAPER_CROWDED_LEVEL_HALF_UNIT),
            ("time average of D_t^0 (mean over replications)", across["time_average_d0_mean"],
             config.PAPER_CROWDED_LEVEL, config.PAPER_CROWDED_LEVEL_HALF_UNIT),
            ("mu * gamma_D", params.mu * gains.gamma_d, config.PAPER_MU_GAMMA_D,
             config.PAPER_MU_GAMMA_D_HALF_UNIT),
        ]
    )
    metrics = {
        "path_seed": config.PATH_SEED,
        "replication_seed": config.REPLICATION_SEED,
        "time_steps": n_steps,
        "dt": config.DT,
        "horizon": config.HORIZON,
        "figure1_path": diagnostics,
        "replications": summary,
        "across_replications": across,
        "started_at_crowded_level": {
            "d0": config.D0_TRANSIENT_CHECK,
            "time_average_d_mean": float(centred.d.mean()),
            "time_average_d0_mean": float(centred.d0.mean()),
        },
    }
    save_table(comparison, "exp2_comparison.csv", results_dir)
    save_metrics(metrics, "exp2_metrics.json", results_dir)

    print(comparison.to_string(index=False))
    print(metrics)
    return {"comparison": comparison, "metrics": metrics}


if __name__ == "__main__":
    run()
