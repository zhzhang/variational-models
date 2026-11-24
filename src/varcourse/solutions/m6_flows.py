"""Module 6 - Normalizing flows as variational posteriors, and continuous flows."""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class PlanarFlow(nn.Module):
    """f(z) = z + u_hat h(w^T z + b), h = tanh, with u_hat enforcing invertibility (w^T u_hat >= -1)."""

    def __init__(self, dim):
        super().__init__()
        self.u = nn.Parameter(torch.randn(dim) * 0.1)
        self.w = nn.Parameter(torch.randn(dim) * 0.1)
        self.b = nn.Parameter(torch.zeros(1))

    def u_hat(self):
        # >>> SOLUTION
        wu = self.w @ self.u
        m = -1 + F.softplus(wu)
        return self.u + (m - wu) * self.w / (self.w @ self.w)
        # <<< SOLUTION

    def forward(self, z):
        """Return (f(z), log|det df/dz|) for z of shape (n, dim)."""
        # >>> SOLUTION
        u = self.u_hat()
        a = z @ self.w + self.b
        f = z + u * torch.tanh(a)[:, None]
        psi = (1 - torch.tanh(a) ** 2)[:, None] * self.w  # h'(a) w
        logdet = torch.log((1 + psi @ u).abs() + 1e-12)
        return f, logdet
        # <<< SOLUTION


class AffineCoupling(nn.Module):
    """RealNVP coupling: x_b' = x_b * exp(s(x_a)) + t(x_a), x_a unchanged."""

    def __init__(self, dim, mask, hidden=64):
        super().__init__()
        self.register_buffer("mask", mask.float())
        self.net = nn.Sequential(nn.Linear(dim, hidden), nn.Tanh(), nn.Linear(hidden, hidden), nn.Tanh(),
                                 nn.Linear(hidden, 2 * dim))
        nn.init.zeros_(self.net[-1].weight); nn.init.zeros_(self.net[-1].bias)

    def _st(self, x_a):
        s, t = self.net(x_a).chunk(2, dim=-1)
        return torch.tanh(s), t

    def forward(self, x):
        # >>> SOLUTION
        x_a = x * self.mask
        s, t = self._st(x_a)
        s, t = s * (1 - self.mask), t * (1 - self.mask)
        y = x_a + (1 - self.mask) * (x * s.exp() + t)
        return y, s.sum(-1)
        # <<< SOLUTION

    def inverse(self, y):
        # >>> SOLUTION
        y_a = y * self.mask
        s, t = self._st(y_a)
        s, t = s * (1 - self.mask), t * (1 - self.mask)
        x = y_a + (1 - self.mask) * (y - t) * (-s).exp()
        return x, -s.sum(-1)
        # <<< SOLUTION


class FlowSequence(nn.Module):
    def __init__(self, layers):
        super().__init__()
        self.layers = nn.ModuleList(layers)

    def forward(self, z):
        logdet = torch.zeros(z.shape[0])
        for layer in self.layers:
            z, ld = layer(z)
            logdet = logdet + ld
        return z, logdet


def realnvp(dim=2, n_layers=4, hidden=64):
    masks = [torch.arange(dim) % 2 == (i % 2) for i in range(n_layers)]
    return FlowSequence([AffineCoupling(dim, m_, hidden) for m_ in masks])


def planar(dim=2, n_layers=8):
    return FlowSequence([PlanarFlow(dim) for _ in range(n_layers)])


def flow_elbo(flow, log_target, n=256, dim=2):
    """ELBO = E_{z0~N(0,I)}[log p~(f(z0)) - log q0(z0) + log|det|], for an unnormalised target."""
    # >>> SOLUTION
    z0 = torch.randn(n, dim)
    log_q0 = (-0.5 * z0 ** 2 - 0.5 * math.log(2 * math.pi)).sum(-1)
    zk, logdet = flow(z0)
    return (log_target(zk) - log_q0 + logdet).mean()
    # <<< SOLUTION


def fit_flow(flow, log_target, steps=1000, lr=1e-2, n=256, dim=2):
    opt = torch.optim.Adam(flow.parameters(), lr=lr)
    hist = []
    for _ in range(steps):
        loss = -flow_elbo(flow, log_target, n, dim)
        opt.zero_grad(); loss.backward(); opt.step()
        hist.append(-loss.item())
    return hist


# Unnormalised 2-D targets (Rezende & Mohamed 2015, Table 1).
def energy_ring(z):
    z1, z2 = z[:, 0], z[:, 1]
    r = z.norm(dim=-1)
    u = 0.5 * ((r - 2) / 0.4) ** 2 - torch.log(torch.exp(-0.5 * ((z1 - 2) / 0.6) ** 2) +
                                                 torch.exp(-0.5 * ((z1 + 2) / 0.6) ** 2) + 1e-12)
    return -u


def energy_banana(z):
    z1, z2 = z[:, 0], z[:, 1]
    w1 = torch.sin(2 * math.pi * z1 / 4)
    return -0.5 * ((z2 - w1) / 0.4) ** 2 - 0.5 * (z1 / 2.0) ** 2


# --- Continuous normalizing flows -------------------------------------------------

def divergence(v, z, t):
    """Exact divergence of v(z, t) w.r.t. z via autograd (fine for small dim)."""
    z = z.requires_grad_(True)
    out = v(z, t)
    div = torch.zeros(z.shape[0])
    for i in range(z.shape[1]):
        div = div + torch.autograd.grad(out[:, i].sum(), z, create_graph=True)[0][:, i]
    return out, div


def integrate_cnf(v, z0, t0=0.0, t1=1.0, steps=100):
    """RK4 integrate dz/dt = v and d log p/dt = -div v. Returns (z1, delta_logp = log p1(z1) - log p0(z0))."""
    # >>> SOLUTION
    h = (t1 - t0) / steps

    def rhs(z, t):
        with torch.enable_grad():
            out, div = divergence(v, z.detach(), t)
        return out.detach(), -div.detach()

    z, dlogp, t = z0.clone(), torch.zeros(z0.shape[0]), t0
    for _ in range(steps):
        k1z, k1l = rhs(z, t)
        k2z, k2l = rhs(z + 0.5 * h * k1z, t + 0.5 * h)
        k3z, k3l = rhs(z + 0.5 * h * k2z, t + 0.5 * h)
        k4z, k4l = rhs(z + h * k3z, t + h)
        z = z + h / 6 * (k1z + 2 * k2z + 2 * k3z + k4z)
        dlogp = dlogp + h / 6 * (k1l + 2 * k2l + 2 * k3l + k4l)
        t += h
    return z, dlogp
    # <<< SOLUTION
