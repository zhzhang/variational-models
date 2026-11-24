"""Module 1 - EM for Gaussian mixtures (as coordinate ascent on the ELBO) and mean-field Ising."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.special import logsumexp


@dataclass
class GMMParams:
    weights: np.ndarray  # (K,)
    means: np.ndarray    # (K, D)
    covs: np.ndarray     # (K, D, D)


def mvn_logpdf(X, mean, cov):
    """Row-wise log N(x; mean, cov) for X of shape (N, D)."""
    D = X.shape[1]
    L = np.linalg.cholesky(cov)
    sol = np.linalg.solve(L, (X - mean).T)
    maha = np.sum(sol ** 2, axis=0)
    logdet = 2 * np.sum(np.log(np.diag(L)))
    return -0.5 * (D * np.log(2 * np.pi) + logdet + maha)


def component_log_joint(X, params: GMMParams):
    """(N, K) matrix of log pi_k + log N(x_n | mu_k, Sigma_k)."""
    return np.stack(
        [np.log(params.weights[k]) + mvn_logpdf(X, params.means[k], params.covs[k])
         for k in range(len(params.weights))],
        axis=1,
    )


def log_likelihood(X, params: GMMParams) -> float:
    return float(logsumexp(component_log_joint(X, params), axis=1).sum())


def e_step(X, params: GMMParams):
    """Return responsibilities r (N, K) = p(z_n = k | x_n) and the log-likelihood."""
    # >>> SOLUTION
    lj = component_log_joint(X, params)
    lse = logsumexp(lj, axis=1, keepdims=True)
    return np.exp(lj - lse), float(lse.sum())
    # <<< SOLUTION


def m_step(X, resp, reg: float = 1e-6) -> GMMParams:
    """Maximise the expected complete-data log-likelihood given responsibilities."""
    # >>> SOLUTION
    N, D = X.shape
    Nk = resp.sum(axis=0) + 1e-12
    weights = Nk / N
    means = (resp.T @ X) / Nk[:, None]
    covs = np.empty((len(Nk), D, D))
    for k in range(len(Nk)):
        diff = X - means[k]
        covs[k] = (resp[:, k, None] * diff).T @ diff / Nk[k] + reg * np.eye(D)
    return GMMParams(weights, means, covs)
    # <<< SOLUTION


def elbo(X, params: GMMParams, resp) -> float:
    """ELBO(q, theta) = sum_n sum_k r_nk [log pi_k + log N(x_n|mu_k,Sigma_k) - log r_nk]."""
    # >>> SOLUTION
    lj = component_log_joint(X, params)
    safe = np.where(resp > 0, resp, 1.0)
    return float(np.sum(resp * (lj - np.log(safe))))
    # <<< SOLUTION


def init_params(X, K, rng) -> GMMParams:
    N, D = X.shape
    idx = rng.choice(N, size=K, replace=False)
    cov = np.cov(X.T) + 1e-3 * np.eye(D)
    return GMMParams(np.full(K, 1.0 / K), X[idx].copy(), np.repeat(cov[None], K, axis=0))


def fit_em(X, K, n_iter=100, rng=None, params: GMMParams | None = None, tol=1e-8):
    """Run EM. Returns (params, history) where history holds per-iteration dicts
    with the log-likelihood before the M-step and the ELBO after it."""
    rng = rng or np.random.default_rng()
    params = params or init_params(X, K, rng)
    history = []
    prev = -np.inf
    for _ in range(n_iter):
        resp, ll = e_step(X, params)
        params = m_step(X, resp)
        history.append({"loglik": ll, "elbo_after_m": elbo(X, params, resp)})
        if ll - prev < tol:
            break
        prev = ll
    return params, history


def sample_gmm(n, params: GMMParams, rng):
    z = rng.choice(len(params.weights), size=n, p=params.weights)
    X = np.stack([rng.multivariate_normal(params.means[k], params.covs[k]) for k in z])
    return X, z


# --- Mean-field Ising -------------------------------------------------------

def ising_grid_couplings(L: int, J: float = 1.0):
    """Coupling matrix for an L x L periodic nearest-neighbour Ising grid."""
    n = L * L
    Jm = np.zeros((n, n))
    for i in range(L):
        for j in range(L):
            a = i * L + j
            for di, dj in ((1, 0), (0, 1)):
                b = ((i + di) % L) * L + (j + dj) % L
                Jm[a, b] = Jm[b, a] = J
    return Jm


def mean_field_ising(Jm, h, beta, n_iter=500, damping=0.5, m0=None):
    """Iterate the mean-field self-consistency m_i = tanh(beta (sum_j J_ij m_j + h_i))."""
    n = Jm.shape[0]
    m = np.full(n, 0.5) if m0 is None else np.asarray(m0, float).copy()
    h = np.broadcast_to(np.asarray(h, float), (n,))
    for _ in range(n_iter):
        # >>> SOLUTION
        new = np.tanh(beta * (Jm @ m + h))
        m = damping * m + (1 - damping) * new
        # <<< SOLUTION
    return m


def mean_field_free_energy(Jm, h, beta, m):
    """Variational free energy F(q) = <E>_q - H(q)/beta for a factorised q with means m."""
    h = np.broadcast_to(np.asarray(h, float), m.shape)
    energy = -0.5 * m @ Jm @ m - h @ m
    p = np.clip((1 + m) / 2, 1e-12, 1 - 1e-12)
    entropy = -np.sum(p * np.log(p) + (1 - p) * np.log(1 - p))
    return float(energy - entropy / beta)
