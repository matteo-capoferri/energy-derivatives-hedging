"""Correlated Brownian shocks for the two Brent futures."""

import numpy as np


def prepare_brownians(time_steps, n_paths, correlation, seed):
    """Build two correlated Brownian paths on the fixing grid for each simulation.

    Inputs are time increments in years, path count, correlation and seed.
    Returns cumulative times and one Brownian matrix for each future. The
    sample uses opposite shock pairs and one unpaired draw for odd counts.
    """
    steps = np.asarray(time_steps, dtype=float)
    if steps.ndim != 1 or not np.isfinite(steps).all() or np.any(steps < 0):
        raise ValueError("Time steps must be finite non-negative intervals")
    if not -1 <= correlation <= 1:
        raise ValueError("Correlation must be between -1 and 1")
    if not isinstance(n_paths, (int, np.integer)) or n_paths < 1:
        raise ValueError("The number of Monte Carlo paths must be positive")

    draws = np.random.default_rng(seed).standard_normal(((n_paths + 1) // 2, len(steps), 2))
    shocks = np.concatenate((draws, -draws[:n_paths // 2]))
    root_steps = np.sqrt(steps)
    front = np.cumsum(root_steps * shocks[:, :, 0], axis=1)
    second = np.cumsum(root_steps * (correlation * shocks[:, :, 0]
                       + np.sqrt(1 - correlation**2) * shocks[:, :, 1]), axis=1)
    return np.cumsum(steps), front, second
