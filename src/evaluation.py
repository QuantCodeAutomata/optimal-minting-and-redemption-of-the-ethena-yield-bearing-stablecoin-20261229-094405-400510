"""Comparison of computed values with the values reported in the paper."""

import json
from pathlib import Path

import pandas as pd

from src import config

REPRODUCED = "reproduced"
PARTIAL = "partially reproduced"
NOT_REPRODUCED = "not reproduced"


def verdict(computed: float, paper: float, half_unit: float = 0.0) -> str:
    """Verdict for one reported number.

    Reproduced: within the rounding of the paper's number, or within 10% with the
    same sign. Not reproduced: opposite sign or more than 50% away.
    """
    if abs(computed - paper) <= half_unit * (1.0 + 1e-9):
        return REPRODUCED
    if computed * paper <= 0.0:
        return NOT_REPRODUCED
    relative = abs(computed - paper) / abs(paper)
    if relative <= config.REPRODUCED_REL_TOL:
        return REPRODUCED
    return NOT_REPRODUCED if relative > config.MATERIAL_REL_TOL else PARTIAL


def comparison_table(rows: list[tuple[str, float, float, float]]) -> pd.DataFrame:
    """Table of (metric, computed, paper, half_unit) rows with relative difference and verdict."""
    if not rows:
        raise ValueError("no rows to compare")
    return pd.DataFrame(
        [
            {
                "metric": name,
                "computed": computed,
                "paper": paper,
                "relative_difference": abs(computed - paper) / abs(paper),
                "within_paper_rounding": abs(computed - paper) <= half_unit * (1.0 + 1e-9),
                "verdict": verdict(computed, paper, half_unit),
            }
            for name, computed, paper, half_unit in rows
        ]
    )


def results_path(name: str, results_dir: str = config.RESULTS_DIR) -> Path:
    """Path of an output file in the results directory, which is created if absent."""
    directory = Path(results_dir)
    directory.mkdir(parents=True, exist_ok=True)
    return directory / name


def save_table(table: pd.DataFrame, name: str, results_dir: str = config.RESULTS_DIR) -> Path:
    """Write a summary table as CSV."""
    path = results_path(name, results_dir)
    table.to_csv(path, index=False, float_format="%.12g")
    return path


def save_metrics(metrics: dict, name: str, results_dir: str = config.RESULTS_DIR) -> Path:
    """Write a dictionary of aggregate metrics as JSON."""
    path = results_path(name, results_dir)
    path.write_text(json.dumps(metrics, indent=2) + "\n")
    return path
