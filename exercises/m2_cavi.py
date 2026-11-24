# EXERCISE FILE - generated from src/varcourse/solutions/m2_cavi.py.
# Fill in every `raise NotImplementedError`, then run:
#     uv run pytest --impl=exercises tests/test_m2_cavi.py
"""Module 2 - Coordinate-ascent and stochastic variational inference.

Model (Blei, Kucukelbir & McAuliffe 2017, section 3), generalised to D dimensions:

    mu_k ~ N(0, sigma2 I),  k = 1..K
    c_i  ~ Categorical(1/K)
    x_i | c_i, mu ~ N(mu_{c_i}, I)

Mean-field family: q(mu_k) = N(m_k, s2_k I), q(c_i) = Categorical(phi_i).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.special import logsumexp


@dataclass
class VariationalParams:
    m: np.ndarray    # (K, D) means of q(mu_k)
    s2: np.ndarray   # (K,)   isotropic variances of q(mu_k)
    phi: np.ndarray  # (N, K) assignment probabilities


def update_phi(X, m, s2):
    """Optimal q(c_i) given q(mu): log phi_ik = x_i.m_k - (D s2_k + |m_k|^2)/2 + const."""
    raise NotImplementedError("TODO: implement this (see the textbook chapter)")


def update_mu(X, phi, sigma2):
    """Optimal q(mu_k) given q(c): precision 1/sigma2 + N_k, mean sum_i phi_ik x_i / precision."""
    raise NotImplementedError("TODO: implement this (see the textbook chapter)")


def elbo(X, vp: VariationalParams, sigma2) -> float:
    N, D = X.shape
    K = vp.m.shape[0]
    raise NotImplementedError("TODO: implement this (see the textbook chapter)")


def init_variational(X, K, rng) -> VariationalParams:
    N, D = X.shape
    m = X[rng.choice(N, K, replace=False)] + 0.1 * rng.normal(size=(K, D))
    s2 = np.ones(K)
    return VariationalParams(m, s2, update_phi(X, m, s2))


def cavi(X, K, sigma2=10.0, n_iter=100, rng=None, tol=1e-10):
    rng = rng or np.random.default_rng()
    vp = init_variational(X, K, rng)
    history = [elbo(X, vp, sigma2)]
    for _ in range(n_iter):
        vp.phi = update_phi(X, vp.m, vp.s2)
        vp.m, vp.s2 = update_mu(X, vp.phi, sigma2)
        history.append(elbo(X, vp, sigma2))
        if history[-1] - history[-2] < tol:
            break
    return vp, history


def svi(X, K, sigma2=10.0, n_steps=500, batch_size=64, tau=1.0, kappa=0.7, rng=None):
    """Stochastic VI with natural-gradient steps on the global q(mu_k).

    Natural parameters of q(mu_k): eta1 = m_k / s2_k (vector), eta2 = 1 / s2_k (precision).
    Each step: local phi on a minibatch, form the "as if the minibatch were the whole
    dataset" estimate eta_hat, then eta <- (1 - rho) eta + rho eta_hat.
    """
    rng = rng or np.random.default_rng()
    N, D = X.shape
    vp = init_variational(X, K, rng)
    eta2 = 1.0 / vp.s2
    eta1 = vp.m * eta2[:, None]
    for t in range(n_steps):
        idx = rng.choice(N, size=batch_size, replace=False)
        Xb = X[idx]
        raise NotImplementedError("TODO: implement this (see the textbook chapter)")
    vp.m, vp.s2 = eta1 / eta2[:, None], 1.0 / eta2
    vp.phi = update_phi(X, vp.m, vp.s2)
    return vp


def sample_data(N, K, D=2, sigma2=10.0, rng=None):
    rng = rng or np.random.default_rng()
    mu = rng.normal(0, np.sqrt(sigma2), size=(K, D))
    c = rng.integers(K, size=N)
    return mu[c] + rng.normal(size=(N, D)), mu, c


# --- Normal-Gamma model (Bishop PRML 10.1.3) --------------------------------

def normal_gamma_cavi(x, mu0=0.0, lam0=1.0, a0=1.0, b0=1.0, n_iter=50):
    """CAVI for x_n ~ N(mu, 1/tau), mu | tau ~ N(mu0, 1/(lam0 tau)), tau ~ Gamma(a0, b0).

    Returns dict with mu_N, lam_N (precision of q(mu)), a_N, b_N.
    """
    x = np.asarray(x, float)
    N, xbar = len(x), x.mean()
    E_tau = a0 / b0
    raise NotImplementedError("TODO: implement this (see the textbook chapter)")
    return {"mu_N": mu_N, "lam_N": lam_N, "a_N": a_N, "b_N": b_N}


def normal_gamma_exact(x, mu0=0.0, lam0=1.0, a0=1.0, b0=1.0):
    """Exact Normal-Gamma posterior parameters (conjugate update)."""
    x = np.asarray(x, float)
    N, xbar = len(x), x.mean()
    return {
        "mu": (lam0 * mu0 + N * xbar) / (lam0 + N),
        "lam": lam0 + N,
        "a": a0 + N / 2,
        "b": b0 + 0.5 * np.sum((x - xbar) ** 2) + lam0 * N * (xbar - mu0) ** 2 / (2 * (lam0 + N)),
    }


# --- Mean field on a correlated Gaussian -----------------------------------

def mean_field_gaussian(mu, Lambda, n_iter=20, m0=None):
    """CAVI for q(z1)q(z2)... approximating N(mu, Lambda^{-1}).

    Each factor is N(m_j, 1/Lambda_jj) with m_j = mu_j - (1/Lambda_jj) sum_{k!=j} Lambda_jk (m_k - mu_k).
    Returns (trajectory of means (n_iter*d+1, d), factor variances (d,)).
    """
    mu, Lambda = np.asarray(mu, float), np.asarray(Lambda, float)
    d = len(mu)
    m = np.zeros(d) if m0 is None else np.asarray(m0, float).copy()
    traj = [m.copy()]
    for _ in range(n_iter):
        for j in range(d):
            raise NotImplementedError("TODO: implement this (see the textbook chapter)")
            traj.append(m.copy())
    return np.array(traj), 1.0 / np.diag(Lambda)
