"""Brownian increments."""

import numpy as np
import pytest

from data.generate_synthetic import brownian_increments


def test_shapes_and_reproducibility():
    first = brownian_increments([1, 2], 50, 1e-3, 0.0)
    second = brownian_increments([1, 2], 50, 1e-3, 0.0)
    assert first[0].shape == first[1].shape == (2, 50)
    assert np.array_equal(first[0], second[0]) and np.array_equal(first[1], second[1])
    assert not np.array_equal(first[0][0], first[0][1])


@pytest.mark.parametrize("eta", [0.0, 0.7, -0.7])
def test_variance_and_correlation(eta):
    dt = 1e-3
    dw, db = brownian_increments([3], 200_000, dt, eta)
    assert dw.var() == pytest.approx(dt, rel=0.02)
    assert db.var() == pytest.approx(dt, rel=0.02)
    assert np.corrcoef(dw[0], db[0])[0, 1] == pytest.approx(eta, abs=0.01)


@pytest.mark.parametrize(
    "args", [([], 10, 0.1, 0.0), ([1], 0, 0.1, 0.0), ([1], 10, 0.0, 0.0), ([1], 10, 0.1, 2.0)]
)
def test_invalid_arguments(args):
    with pytest.raises(ValueError):
        brownian_increments(*args)
