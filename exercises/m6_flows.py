# EXERCISE FILE - generated from src/varcourse/solutions/m6_flows.py.
# Fill in every `raise NotImplementedError`, then run:
#     uv run pytest --impl=exercises tests/test_m6_flows.py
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
        raise NotImplementedError("TODO: implement this (see the textbook chapter)")

    def forward(self, z):
        """Return (f(z), log|det df/dz|) for z of shape (n, dim)."""
        raise NotImplementedError("TODO: implement this (see the textbook chapter)")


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
        raise NotImplementedError("TODO: implement this (see the textbook chapter)")

    def inverse(self, y):
        raise NotImplementedError("TODO: implement this (see the textbook chapter)")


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
    raise NotImplementedError("TODO: implement this (see the textbook chapter)")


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
    raise NotImplementedError("TODO: implement this (see the textbook chapter)")
