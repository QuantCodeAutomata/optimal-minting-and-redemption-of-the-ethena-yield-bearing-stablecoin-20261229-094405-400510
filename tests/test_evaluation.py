"""Verdict rules of the comparison with the paper."""

import pytest

from src import evaluation


@pytest.mark.parametrize(
    "computed, paper, half_unit, expected",
    [
        (1.05, 1.0, 0.0, evaluation.REPRODUCED),
        (1.3, 1.0, 0.0, evaluation.PARTIAL),
        (1.6, 1.0, 0.0, evaluation.NOT_REPRODUCED),
        (-1.0, 1.0, 0.0, evaluation.NOT_REPRODUCED),
        (0.0024, 0.002, 0.0005, evaluation.REPRODUCED),
    ],
)
def test_verdict(computed, paper, half_unit, expected):
    assert evaluation.verdict(computed, paper, half_unit) == expected


def test_comparison_table_requires_rows():
    with pytest.raises(ValueError):
        evaluation.comparison_table([])
