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
    # >>> SOLUTION
    terms = 0.5 * (np.log(var2 / var1) + (var1 + (mu1 - mu2) ** 2) / var2 - 1.0)
    return terms.sum(axis=-1) if terms.ndim else terms
    # <<< SOLUTION


def mvn_kl(mu1, cov1, mu2, cov2):
    """KL between two full-covariance multivariate Gaussians."""
    mu1, mu2 = np.asarray(mu1, float), np.asarray(mu2, float)
    cov1, cov2 = np.asarray(cov1, float), np.asarray(cov2, float)
    # >>> SOLUTION
    d = mu1.shape[0]
    cov2_inv = np.linalg.inv(cov2)
    diff = mu2 - mu1
    _, logdet1 = np.linalg.slogdet(cov1)
    _, logdet2 = np.linalg.slogdet(cov2)
    return 0.5 * (np.trace(cov2_inv @ cov1) + diff @ cov2_inv @ diff - d + logdet2 - logdet1)
    # <<< SOLUTION


def gaussian_logpdf(x, mu, var):
    x = np.asarray(x, float)
    return -0.5 * (np.log(2 * np.pi * var) + (x - mu) ** 2 / var)


def mc_kl(sample_q, log_q, log_p, n, rng):
    """Monte Carlo estimate of KL(q || p).

    Returns ``(estimate, standard_error)``. ``sample_q(n, rng)`` draws n samples;
    ``log_q`` and ``log_p`` evaluate log densities elementwise.
    """
    # >>> SOLUTION
    z = sample_q(n, rng)
    vals = log_q(z) - log_p(z)
    return float(vals.mean()), float(vals.std(ddof=1) / np.sqrt(n))
    # <<< SOLUTION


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

    # >>> SOLUTION
    def objective(params):
        mu, log_sigma = params
        log_q = gaussian_logpdf(grid, mu, np.exp(2 * log_sigma))
        q = np.exp(log_q)
        if direction == "reverse":
            return float(np.sum(q * (log_q - log_p)) * dx)
        if direction == "forward":
            return float(np.sum(p * (log_p - log_q)) * dx)
        raise ValueError(f"unknown direction {direction!r}")

    res = optimize.minimize(objective, x0=[init[0], np.log(init[1])], method="Nelder-Mead",
                            options={"xatol": 1e-6, "fatol": 1e-9, "maxiter": 4000})
    return float(res.x[0]), float(np.exp(res.x[1]))
    # <<< SOLUTION
