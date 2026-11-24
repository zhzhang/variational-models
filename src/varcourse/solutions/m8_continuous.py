"""Module 8 - Continuous time: variational diffusion models and score SDEs.

Conventions. Variance-preserving forward process z_t = alpha_t x + sigma_t eps with
alpha_t^2 = sigmoid(lambda_t), sigma_t^2 = sigmoid(-lambda_t), where lambda_t = log SNR(t)
decreases from lambda_max at t=0 to lambda_min at t=1.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


# --- log-SNR schedules ---------------------------------------------------------

def linear_logsnr(t, lmax=10.0, lmin=-10.0):
    return lmax + (lmin - lmax) * t


def cosine_logsnr(t, lmax=10.0, lmin=-10.0):
    """-2 log tan(a t + b), with a, b chosen so the endpoints are lmax and lmin."""
    b = math.atan(math.exp(-lmax / 2))
    a = math.atan(math.exp(-lmin / 2)) - b
    return -2 * torch.log(torch.tan(a * t + b))


def alpha_sigma(logsnr):
    return torch.sigmoid(logsnr).sqrt(), torch.sigmoid(-logsnr).sqrt()


def _logsnr_and_derivative(logsnr_fn, t):
    t = t.detach().requires_grad_(True)
    with torch.enable_grad():
        lam = logsnr_fn(t)
        dlam = torch.autograd.grad(lam.sum(), t, create_graph=True)[0]
    return lam, dlam


def continuous_diffusion_loss(x, xhat_fn, logsnr_fn, t=None):
    """Per-example continuous-time diffusion loss (VDM eq. 17), one Monte Carlo sample of t and eps:

        L_inf = -1/2 * SNR'(t) * || x - xhat(z_t; t) ||^2,   t ~ U(0, 1).

    xhat_fn(z, logsnr) predicts x from z_t. Returns shape (batch,).
    """
    B = x.shape[0]
    t = torch.rand(B) if t is None else t
    # >>> SOLUTION
    lam, dlam = _logsnr_and_derivative(logsnr_fn, t)
    a, s = alpha_sigma(lam)
    bshape = (-1,) + (1,) * (x.dim() - 1)
    z = a.view(bshape) * x + s.view(bshape) * torch.randn_like(x)
    snr_prime = lam.exp() * dlam
    err = (x - xhat_fn(z, lam)).flatten(1).pow(2).sum(1)
    return -0.5 * snr_prime * err
    # <<< SOLUTION


def discrete_diffusion_loss(x, xhat_fn, logsnr_fn, T):
    """T-step diffusion loss (VDM eq. 13): T/2 * (SNR(s) - SNR(t)) * ||x - xhat(z_t)||^2,
    with t = i/T, s = (i-1)/T and i uniform on 1..T. Returns shape (batch,)."""
    B = x.shape[0]
    # >>> SOLUTION
    i = torch.randint(1, T + 1, (B,)).float()
    t, s = i / T, (i - 1) / T
    lam_t, lam_s = logsnr_fn(t), logsnr_fn(s)
    a, sg = alpha_sigma(lam_t)
    bshape = (-1,) + (1,) * (x.dim() - 1)
    z = a.view(bshape) * x + sg.view(bshape) * torch.randn_like(x)
    err = (x - xhat_fn(z, lam_t)).flatten(1).pow(2).sum(1)
    return 0.5 * T * (lam_s.exp() - lam_t.exp()) * err
    # <<< SOLUTION


def gaussian_xhat(data_var, data_mean=0.0):
    """Exact E[x | z] for x ~ N(data_mean, data_var I)."""
    def xhat(z, lam):
        a, s = alpha_sigma(lam)
        bshape = (-1,) + (1,) * (z.dim() - 1)
        a, s = a.view(bshape), s.view(bshape)
        gain = a * data_var / (a ** 2 * data_var + s ** 2)
        return data_mean + gain * (z - a * data_mean)
    return xhat


class MonotoneLogSNR(nn.Module):
    """Learned log-SNR schedule (VDM appendix): monotone in t via positive weights,
    rescaled so lambda(0) = lmax and lambda(1) = lmin exactly (endpoints may also be learned)."""

    def __init__(self, lmax=10.0, lmin=-10.0, hidden=64):
        super().__init__()
        self.lmax, self.lmin = lmax, lmin
        self.l1 = nn.Linear(1, 1)
        self.l2 = nn.Linear(1, hidden)
        self.l3 = nn.Linear(hidden, 1)

    @staticmethod
    def _pos(layer, x):
        return F.linear(x, F.softplus(layer.weight), layer.bias)  # positive weights -> monotone

    def _gamma(self, t):
        h1 = self._pos(self.l1, t[:, None])
        h2 = torch.sigmoid(self._pos(self.l2, h1))
        return (h1 + self._pos(self.l3, h2))[:, 0]

    def forward(self, t):
        g0, g1 = self._gamma(torch.zeros(1)), self._gamma(torch.ones(1))
        g = (self._gamma(t) - g0) / (g1 - g0)
        return self.lmax + (self.lmin - self.lmax) * g


# --- VP SDE ---------------------------------------------------------------------

BETA_MIN, BETA_MAX = 0.1, 20.0


def vp_beta(t):
    return BETA_MIN + t * (BETA_MAX - BETA_MIN)


def vp_marginal(t):
    """Mean coefficient m_t and std s_t of q(x_t | x_0) = N(m_t x_0, s_t^2 I) for the VP SDE."""
    # >>> SOLUTION
    integral = BETA_MIN * t + 0.5 * (BETA_MAX - BETA_MIN) * t ** 2
    m = torch.exp(-0.5 * integral)
    return m, (1 - m ** 2).sqrt()
    # <<< SOLUTION


def vp_gmm_score(x, t, weights, means, var):
    """Exact score of q_t for x_0 ~ sum_k w_k N(mu_k, var I) under the VP SDE."""
    m, s = vp_marginal(t)
    m, s = m[:, None], s[:, None]
    v = m ** 2 * var + s ** 2
    diff = x[:, None, :] - m[:, None] * means[None]
    logits = torch.log(weights)[None] - 0.5 * (diff ** 2).sum(-1) / v - 0.5 * x.shape[1] * torch.log(v)
    r = torch.softmax(logits, -1)
    return -(r[..., None] * diff).sum(1) / v


@torch.no_grad()
def reverse_sde_sample(score_fn, shape, steps=500, t_eps=1e-3, generator=None):
    """Euler-Maruyama on dx = [f - g^2 score] dt + g dw_bar, from t=1 to t=t_eps."""
    x = torch.randn(shape, generator=generator)
    ts = torch.linspace(1.0, t_eps, steps + 1)
    for i in range(steps):
        t, dt = ts[i], ts[i + 1] - ts[i]  # dt < 0
        tt = torch.full((shape[0],), float(t))
        # >>> SOLUTION
        beta = vp_beta(tt)[:, None]
        drift = -0.5 * beta * x - beta * score_fn(x, tt)
        x = x + drift * dt + beta.sqrt() * (-dt).sqrt() * torch.randn(shape, generator=generator)
        # <<< SOLUTION
    return x


def pf_ode_velocity(score_fn):
    """dx/dt = f(x, t) - 1/2 g(t)^2 score(x, t)."""
    # >>> SOLUTION
    def v(x, t):
        beta = vp_beta(t)[:, None]
        return -0.5 * beta * x - 0.5 * beta * score_fn(x, t)
    return v
    # <<< SOLUTION


@torch.no_grad()
def pf_ode_sample(score_fn, shape, steps=100, t_eps=1e-3, generator=None):
    """Heun's method on the probability-flow ODE from t=1 to t=t_eps."""
    v = pf_ode_velocity(score_fn)
    x = torch.randn(shape, generator=generator)
    ts = torch.linspace(1.0, t_eps, steps + 1)
    for i in range(steps):
        t0, t1 = ts[i], ts[i + 1]
        tt0, tt1 = torch.full((shape[0],), float(t0)), torch.full((shape[0],), float(t1))
        d0 = v(x, tt0)
        x_pred = x + (t1 - t0) * d0
        x = x + (t1 - t0) * 0.5 * (d0 + v(x_pred, tt1))
    return x


def exact_divergence(v, x, t):
    with torch.enable_grad():
        x = x.detach().requires_grad_(True)
        out = v(x, t)
        div = sum(torch.autograd.grad(out[:, i].sum(), x, retain_graph=True)[0][:, i] for i in range(x.shape[1]))
    return out.detach(), div.detach()


def hutchinson_divergence(v, x, t, n_probes=1):
    """Unbiased estimate E_u[u^T (dv/dx) u] with Rademacher probes u."""
    # >>> SOLUTION
    with torch.enable_grad():
        x = x.detach().requires_grad_(True)
        out = v(x, t)
        est = torch.zeros(x.shape[0])
        for _ in range(n_probes):
            u = torch.randint(0, 2, x.shape).float() * 2 - 1
            jvp = torch.autograd.grad((out * u).sum(), x, retain_graph=True)[0]
            est = est + (jvp * u).flatten(1).sum(1)
    return out.detach(), est.detach() / n_probes
    # <<< SOLUTION


@torch.no_grad()
def pf_ode_log_likelihood(score_fn, x0, steps=200, t0=0.0, divergence="exact"):
    """log p_0(x0) = log N(x_1; 0, I) + int_0^1 div v(x_t, t) dt, integrating the ODE forward (RK4)."""
    v = pf_ode_velocity(score_fn)
    div_fn = exact_divergence if divergence == "exact" else hutchinson_divergence
    x, acc = x0.clone(), torch.zeros(x0.shape[0])
    h = (1.0 - t0) / steps
    t = t0

    def rhs(x, t):
        tt = torch.full((x.shape[0],), t)
        return div_fn(v, x, tt)

    for _ in range(steps):
        k1, d1 = rhs(x, t)
        k2, d2 = rhs(x + 0.5 * h * k1, t + 0.5 * h)
        k3, d3 = rhs(x + 0.5 * h * k2, t + 0.5 * h)
        k4, d4 = rhs(x + h * k3, t + h)
        x = x + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        acc = acc + h / 6 * (d1 + 2 * d2 + 2 * d3 + d4)
        t += h
    log_prior = (-0.5 * x ** 2 - 0.5 * math.log(2 * math.pi)).flatten(1).sum(1)
    return log_prior + acc


def dsm_loss(score_fn, x0, t=None, t_eps=1e-3):
    """Denoising score matching with lambda(t) = s_t^2 weighting:
    E || s_t * score(x_t, t) + eps ||^2."""
    B = x0.shape[0]
    t = torch.rand(B) * (1 - t_eps) + t_eps if t is None else t
    # >>> SOLUTION
    m, s = vp_marginal(t)
    eps = torch.randn_like(x0)
    xt = m[:, None] * x0 + s[:, None] * eps
    return ((s[:, None] * score_fn(xt, t) + eps) ** 2).sum(-1).mean()
    # <<< SOLUTION
