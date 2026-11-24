"""Module 3 - Black-box VI: score-function vs reparameterisation gradients."""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F


def gaussian_log_prob(z, mu, log_sigma):
    return (-0.5 * ((z - mu) / log_sigma.exp()) ** 2 - log_sigma - 0.5 * math.log(2 * math.pi)).sum(-1)


def score_function_grads(f, mu, log_sigma, n_samples, baseline: float | torch.Tensor = 0.0):
    """Per-sample REINFORCE estimates of grad_{mu, log_sigma} E_q[f(z)], q = N(mu, diag sigma^2).

    Returns a tensor of shape (n_samples, 2 * d): [grad_mu, grad_log_sigma] for each sample.
    ``f`` maps (n, d) -> (n,). No gradient flows through f.
    """
    # >>> SOLUTION
    with torch.no_grad():
        eps = torch.randn(n_samples, mu.shape[-1])
        z = mu + log_sigma.exp() * eps
        fz = f(z) - baseline
        # Score of a diagonal Gaussian: d/dmu = (z - mu)/sigma^2 = eps/sigma, d/dlog_sigma = eps^2 - 1.
        score_mu = eps / log_sigma.exp()
        score_ls = eps ** 2 - 1
        return torch.cat([fz[:, None] * score_mu, fz[:, None] * score_ls], dim=1)
    # <<< SOLUTION


def reparam_grads(f, mu, log_sigma, n_samples):
    """Per-sample pathwise estimates of the same gradient, z = mu + sigma * eps."""
    # >>> SOLUTION
    mu = mu.detach().clone().requires_grad_(True)
    log_sigma = log_sigma.detach().clone().requires_grad_(True)
    eps = torch.randn(n_samples, mu.shape[-1])
    z = mu + log_sigma.exp() * eps
    fz = f(z)
    grads = []
    for i in range(n_samples):
        gm, gs = torch.autograd.grad(fz[i], (mu, log_sigma), retain_graph=True)
        grads.append(torch.cat([gm, gs]))
    return torch.stack(grads)
    # <<< SOLUTION


def optimal_control_variate(f_vals, score_vals):
    """Scalar c* minimising Var[(f - c) s] for score s: c* = E[f s^2] / E[s^2] (per coordinate)."""
    # >>> SOLUTION
    return (f_vals[:, None] * score_vals ** 2).mean(0) / (score_vals ** 2).mean(0)
    # <<< SOLUTION


# --- BBVI for Bayesian logistic regression ----------------------------------

def logreg_log_joint(w, X, y, prior_var=1.0):
    """log p(y | X, w) + log p(w) for a batch of weight samples w (n, d)."""
    logits = w @ X.T  # (n, N)
    loglik = -F.binary_cross_entropy_with_logits(logits, y.expand_as(logits), reduction="none").sum(-1)
    logprior = (-0.5 * w ** 2 / prior_var - 0.5 * math.log(2 * math.pi * prior_var)).sum(-1)
    return loglik + logprior


def gaussian_entropy(log_sigma):
    return (log_sigma + 0.5 * math.log(2 * math.pi * math.e)).sum()


def bbvi_logreg(X, y, method="reparam", n_iter=500, n_samples=8, lr=0.05, seed=0):
    """Fit q(w) = N(mu, diag sigma^2) by stochastic ELBO ascent.

    method: "reparam", "score", or "score_baseline" (moving-average baseline).
    Returns (mu, log_sigma, elbo_history) where the history uses a fresh 64-sample estimate.
    """
    g = torch.Generator().manual_seed(seed)
    d = X.shape[1]
    mu = torch.zeros(d, requires_grad=True)
    log_sigma = torch.full((d,), -1.0, requires_grad=True)
    opt = torch.optim.Adam([mu, log_sigma], lr=lr)
    baseline = torch.tensor(0.0)
    history = []
    for _ in range(n_iter):
        opt.zero_grad()
        eps = torch.randn(n_samples, d, generator=g)
        if method == "reparam":
            z = mu + log_sigma.exp() * eps
            loss = -(logreg_log_joint(z, X, y).mean() + gaussian_entropy(log_sigma))
            loss.backward()
        elif method in ("score", "score_baseline"):
            with torch.no_grad():
                z = mu + log_sigma.exp() * eps
                lj = logreg_log_joint(z, X, y)
            b = baseline if method == "score_baseline" else 0.0
            logq = gaussian_log_prob(z, mu, log_sigma)
            # Surrogate whose gradient is the REINFORCE estimator for E_q[log p], plus the
            # analytic entropy gradient.
            surrogate = ((lj - b) * logq).mean() + gaussian_entropy(log_sigma)
            (-surrogate).backward()
            baseline = 0.9 * baseline + 0.1 * lj.mean()
        else:
            raise ValueError(method)
        opt.step()
        with torch.no_grad():
            zz = mu + log_sigma.exp() * torch.randn(64, d, generator=g)
            history.append(float(logreg_log_joint(zz, X, y).mean() + gaussian_entropy(log_sigma)))
    return mu.detach(), log_sigma.detach(), history


def make_logreg_data(N=300, d=10, seed=0):
    g = torch.Generator().manual_seed(seed)
    w = torch.randn(d, generator=g)
    X = torch.randn(N, d, generator=g)
    y = (torch.rand(N, generator=g) < torch.sigmoid(X @ w)).float()
    return X, y, w


# --- Gumbel-softmax ------------------------------------------------------------

def gumbel_softmax(logits, tau, hard=False):
    """Relaxed one-hot sample; with hard=True use the straight-through estimator."""
    # >>> SOLUTION
    u = torch.rand_like(logits).clamp(1e-10, 1 - 1e-10)
    gumbel = -torch.log(-torch.log(u))
    y = F.softmax((logits + gumbel) / tau, dim=-1)
    if not hard:
        return y
    idx = y.argmax(-1, keepdim=True)
    y_hard = torch.zeros_like(y).scatter_(-1, idx, 1.0)
    return y_hard - y.detach() + y
    # <<< SOLUTION
