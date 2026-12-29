"""Shared fixtures. Every experiment uses synthetic inputs, so no market data is loaded."""

import numpy as np
import pytest

from src import hjb
from src.model import FeedbackGains, ModelParams, table1_params


@pytest.fixture(scope="session")
def params() -> ModelParams:
    """Parameters of paper Table 1."""
    return table1_params()


@pytest.fixture(scope="session")
def solution(params: ModelParams) -> tuple[np.ndarray, FeedbackGains]:
    """Value-function coefficients and feedback gains under Table 1."""
    return hjb.optimal_control(params)


@pytest.fixture(scope="session")
def gains(solution: tuple[np.ndarray, FeedbackGains]) -> FeedbackGains:
    """Optimal feedback gains under Table 1."""
    return solution[1]
