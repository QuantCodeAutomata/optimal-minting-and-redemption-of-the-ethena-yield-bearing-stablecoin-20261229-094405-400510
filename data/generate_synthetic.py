"""Synthetic inputs of the experiments: correlated Brownian increments."""

import numpy as np


def brownian_increments(
    seeds: list[int] | list[np.random.SeedSequence],
    n_steps: int,
    dt: float,
    eta: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Increments of the Brownian motions W and B, one independent stream per seed.

    Parameters
    ----------
    seeds: one seed (or spawned ``SeedSequence``) per path.
    n_steps: number of time steps per path.
    dt: time step.
    eta: instantaneous correlation of W and B.

    Returns
    -------
    ``(dw, db)``, each of shape ``(len(seeds), n_steps)``.
    """
    if len(seeds) == 0 or n_steps < 1:
        raise ValueError("at least one seed and one time step are required")
    if dt <= 0.0 or not -1.0 <= eta <= 1.0:
        raise ValueError("dt must be positive and eta must lie in [-1, 1]")
    normals = np.stack(
        [np.random.default_rng(seed).standard_normal((2, n_steps)) for seed in seeds]
    )
    z_w, z_perp = normals[:, 0], normals[:, 1]
    z_b = eta * z_w + np.sqrt(1.0 - eta**2) * z_perp
    return np.sqrt(dt) * z_w, np.sqrt(dt) * z_b
