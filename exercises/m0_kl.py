# EXERCISE FILE - generated from src/varcourse/solutions/m0_kl.py.
# Fill in every `raise NotImplementedError`, then run:
#     uv run pytest --impl=exercises tests/test_m0_kl.py
"""Module 0 - KL divergence, Monte Carlo estimators, forward vs reverse KL."""
from __future__ import annotations

import numpy as np
from scipy import optimize
from scipy.special import logsumexp


def gaussian_kl(mu1, var1, mu2, var2):
    """KL(N(mu1, diag var1) || N(mu2, diag var2)), summed over the last axis.

    Scalars are treated as 1-D Gaussians.
    """
    mu1, var1, mu2, var2 = (np.asarray(a, dtype=float) for a in (mu1, var1, mu2, var2))
    raise NotImplementedError("TODO: implement this (see the textbook chapter)")


def mvn_kl(mu1, cov1, mu2, cov2):
    """KL between two full-covariance multivariate Gaussians."""
    mu1, mu2 = np.asarray(mu1, float), np.asarray(mu2, float)
    cov1, cov2 = np.asarray(cov1, float), np.asarray(cov2, float)
    raise NotImplementedError("TODO: implement this (see the textbook chapter)")


def gaussian_logpdf(x, mu, var):
    x = np.asarray(x, float)
    return -0.5 * (np.log(2 * np.pi * var) + (x - mu) ** 2 / var)


def mc_kl(sample_q, log_q, log_p, n, rng):
    """Monte Carlo estimate of KL(q || p).

    Returns ``(estimate, standard_error)``. ``sample_q(n, rng)`` draws n samples;
    ``log_q`` and ``log_p`` evaluate log densities elementwise.
    """
    raise NotImplementedError("TODO: implement this (see the textbook chapter)")


def mixture_logpdf(x, weights, means, variances):
    """Log density of a 1-D Gaussian mixture."""
    x = np.asarray(x, float)[..., None]
    comps = np.log(np.asarray(weights)) + gaussian_logpdf(x, np.asarray(means), np.asarray(variances))
    return logsumexp(comps, axis=-1)


def fit_gaussian_kl(log_target, grid, direction="reverse", init=(0.0, 1.0)):
    """Fit a 1-D Gaussian q = N(mu, sigma^2) to a normalised target density on a grid.

    ``direction="reverse"`` minimises KL(q || p) (what VI does; mode seeking).
    ``direction="forward"`` minimises KL(p || q) (maximum likelihood; mass covering).
    Returns ``(mu, sigma)``.
    """
    grid = np.asarray(grid, float)
    dx = grid[1] - grid[0]
    log_p = log_target(grid)
    p = np.exp(log_p)
    p = p / (p.sum() * dx)
    log_p = np.log(np.maximum(p, 1e-300))

    raise NotImplementedError("TODO: implement this (see the textbook chapter)")
