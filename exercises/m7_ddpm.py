# EXERCISE FILE - generated from src/varcourse/solutions/m7_ddpm.py.
# Fill in every `raise NotImplementedError`, then run:
#     uv run pytest --impl=exercises tests/test_m7_ddpm.py
"""Module 7 - Denoising diffusion probabilistic models, derived as a hierarchical VAE."""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class Schedule:
    """Discrete-time variance schedule. Index t runs 1..T; tensors are stored at index t-1."""

    def __init__(self, T=1000, kind="linear", beta_1=1e-4, beta_T=0.02):
        self.T = T
        if kind == "linear":
            scale = 1000 / T  # keep the total noise comparable when T changes (Nichol & Dhariwal)
            betas = torch.linspace(beta_1 * scale, beta_T * scale, T, dtype=torch.float64)
        elif kind == "cosine":
            s = 0.008
            steps = torch.arange(T + 1, dtype=torch.float64) / T
            f = torch.cos((steps + s) / (1 + s) * math.pi / 2) ** 2
            betas = (1 - f[1:] / f[:-1]).clamp(max=0.999)
        else:
            raise ValueError(kind)
        self.betas = betas
        self.alphas = 1 - betas
        self.alpha_bar = torch.cumprod(self.alphas, 0)
        self.alpha_bar_prev = torch.cat([torch.ones(1, dtype=torch.float64), self.alpha_bar[:-1]])

    def at(self, name, t):
        """Gather a schedule quantity at integer timesteps t (1-based), shaped to broadcast."""
        return getattr(self, name)[torch.as_tensor(t) - 1].float()


def _b(v, x):
    """Reshape a (batch,) tensor to broadcast against x."""
    return v.reshape(-1, *([1] * (x.dim() - 1))) if v.dim() else v


def q_sample(sched: Schedule, x0, t, eps):
    """Sample x_t ~ q(x_t | x_0) = N(sqrt(abar_t) x0, (1 - abar_t) I) using the given noise."""
    raise NotImplementedError("TODO: implement this (see the textbook chapter)")


def q_posterior(sched: Schedule, x0, xt, t):
    """Mean and variance of q(x_{t-1} | x_t, x_0)."""
    raise NotImplementedError("TODO: implement this (see the textbook chapter)")


# --- Equivalent parameterisations ------------------------------------------------

def eps_to_x0(sched, xt, t, eps):
    raise NotImplementedError("TODO: implement this (see the textbook chapter)")


def x0_to_eps(sched, xt, t, x0):
    raise NotImplementedError("TODO: implement this (see the textbook chapter)")


def eps_to_score(sched, t, eps, like):
    """grad_x log q(x_t) = -eps / sqrt(1 - abar_t)."""
    raise NotImplementedError("TODO: implement this (see the textbook chapter)")


def tweedie_x0(sched, xt, t, score):
    """E[x0 | x_t] = (x_t + (1 - abar_t) score) / sqrt(abar_t)."""
    raise NotImplementedError("TODO: implement this (see the textbook chapter)")


def p_mean_from_eps(sched, xt, t, eps):
    """mu_theta(x_t, t) = (x_t - beta_t / sqrt(1 - abar_t) eps) / sqrt(alpha_t)."""
    raise NotImplementedError("TODO: implement this (see the textbook chapter)")


# --- Objectives ------------------------------------------------------------------

def loss_simple(sched, eps_model, x0):
    """L_simple = E_{t, eps} || eps - eps_theta(x_t, t) ||^2 (mean over batch, sum over dims)."""
    raise NotImplementedError("TODO: implement this (see the textbook chapter)")


def gaussian_kl(mean1, var1, mean2, var2):
    return 0.5 * (torch.log(var2 / var1) + (var1 + (mean1 - mean2) ** 2) / var2 - 1)


@torch.no_grad()
def vlb_terms(sched, eps_fn, x0):
    """Every term of the negative ELBO, in nats, for each example (no Monte Carlo over t).

    Returns a (batch, T + 1) tensor: column 0 is L_0 = -log p(x0 | x1) (Gaussian decoder with
    variance beta_1), columns 1..T-1 are L_{t-1} for t = 2..T, column T is L_T.
    Uses the model variance sigma_t^2 = beta_tilde_t. A single noise draw per term.
    """
    B = x0.shape[0]
    flat = lambda v: v.flatten(1).sum(1)
    out = torch.zeros(B, sched.T + 1)
    raise NotImplementedError("TODO: implement this (see the textbook chapter)")
    return out


# --- Samplers --------------------------------------------------------------------

@torch.no_grad()
def ancestral_sample(sched, eps_fn, shape, var="beta_tilde", return_trajectory=False, generator=None):
    """DDPM ancestral sampling x_T -> x_0. var: 'beta_tilde' or 'beta'."""
    x = torch.randn(shape, generator=generator)
    traj = [x]
    for t in range(sched.T, 0, -1):
        tt = torch.full((shape[0],), t)
        raise NotImplementedError("TODO: implement this (see the textbook chapter)")
        if return_trajectory:
            traj.append(x)
    return (x, traj) if return_trajectory else x


@torch.no_grad()
def ddim_sample(sched, eps_fn, shape, n_steps=50, eta=0.0, generator=None):
    """DDIM (Song et al. 2021) on an evenly spaced subsequence of timesteps."""
    ts = torch.linspace(sched.T, 1, n_steps).round().long().tolist()
    x = torch.randn(shape, generator=generator)
    for i, t in enumerate(ts):
        t_prev = ts[i + 1] if i + 1 < len(ts) else 0
        tt = torch.full((shape[0],), t)
        raise NotImplementedError("TODO: implement this (see the textbook chapter)")
    return x


# --- Analytic noise predictors (exact for Gaussian-mixture data) ---------------------

def gmm_eps(sched, xt, t, weights, means, var):
    """Exact E[eps | x_t] when x0 ~ sum_k w_k N(mu_k, var I). means: (K, d)."""
    ab = _b(sched.at("alpha_bar", t), xt)                       # (B, 1)
    v = ab * var + (1 - ab)                                     # marginal variance per component
    diff = xt[:, None, :] - ab.sqrt()[:, None] * means[None]    # (B, K, d)
    logits = torch.log(weights)[None] - 0.5 * (diff ** 2).sum(-1) / v - 0.5 * xt.shape[1] * torch.log(v)
    r = torch.softmax(logits, -1)                               # responsibilities (B, K)
    score = -(r[..., None] * diff).sum(1) / v
    return -(1 - ab).sqrt() * score


def eight_gaussians(n, radius=4.0, std=0.3, generator=None):
    angles = torch.arange(8) * (2 * math.pi / 8)
    centers = radius * torch.stack([angles.cos(), angles.sin()], 1)
    idx = torch.randint(8, (n,), generator=generator)
    return centers[idx] + std * torch.randn(n, 2, generator=generator), centers


# --- Networks ----------------------------------------------------------------------

def timestep_embedding(t, dim, max_period=10_000):
    half = dim // 2
    freqs = torch.exp(-math.log(max_period) * torch.arange(half, dtype=torch.float32) / half)
    args = t.float()[:, None] * freqs[None]
    return torch.cat([args.sin(), args.cos()], -1)


class MLPDenoiser(nn.Module):
    """eps_theta(x_t, t) for low-dimensional data."""

    def __init__(self, dim=2, hidden=256, t_dim=64, T=1000):
        super().__init__()
        self.t_dim, self.T = t_dim, T
        self.net = nn.Sequential(nn.Linear(dim + t_dim, hidden), nn.SiLU(), nn.Linear(hidden, hidden), nn.SiLU(),
                                 nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, dim))

    def forward(self, x, t):
        return self.net(torch.cat([x, timestep_embedding(t * (1000 / self.T), self.t_dim)], -1))


class ResBlock(nn.Module):
    def __init__(self, ch, t_dim):
        super().__init__()
        self.n1, self.c1 = nn.GroupNorm(8, ch), nn.Conv2d(ch, ch, 3, padding=1)
        self.n2, self.c2 = nn.GroupNorm(8, ch), nn.Conv2d(ch, ch, 3, padding=1)
        self.t = nn.Linear(t_dim, ch)

    def forward(self, x, temb):
        h = self.c1(F.silu(self.n1(x))) + self.t(temb)[:, :, None, None]
        return x + self.c2(F.silu(self.n2(h)))


class TinyUNet(nn.Module):
    """A ~1-2M parameter U-Net for 28x28 images (MNIST / Fashion-MNIST)."""

    def __init__(self, in_ch=1, ch=64, t_dim=128, n_classes: int | None = None):
        super().__init__()
        self.t_dim = t_dim
        self.t_mlp = nn.Sequential(nn.Linear(t_dim, t_dim), nn.SiLU(), nn.Linear(t_dim, t_dim))
        self.class_emb = nn.Embedding(n_classes + 1, t_dim) if n_classes else None  # last index = "null"
        self.inp = nn.Conv2d(in_ch, ch, 3, padding=1)
        self.d1 = ResBlock(ch, t_dim)
        self.down = nn.Conv2d(ch, 2 * ch, 4, stride=2, padding=1)       # 28 -> 14
        self.d2 = ResBlock(2 * ch, t_dim)
        self.mid = ResBlock(2 * ch, t_dim)
        self.up = nn.ConvTranspose2d(2 * ch, ch, 4, stride=2, padding=1)  # 14 -> 28
        self.u1 = ResBlock(ch, t_dim)
        self.out = nn.Sequential(nn.GroupNorm(8, ch), nn.SiLU(), nn.Conv2d(ch, in_ch, 3, padding=1))

    def forward(self, x, t, y=None):
        temb = self.t_mlp(timestep_embedding(t, self.t_dim))
        if self.class_emb is not None:
            y = torch.full((x.shape[0],), self.class_emb.num_embeddings - 1) if y is None else y
            temb = temb + self.class_emb(y)
        h1 = self.d1(self.inp(x), temb)
        h2 = self.mid(self.d2(self.down(h1), temb), temb)
        return self.out(self.u1(self.up(h2) + h1, temb))


def train_denoiser(sched, model, data, steps=2000, batch_size=256, lr=1e-3, log_every=0):
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    hist = []
    for step in range(steps):
        x0 = data[torch.randint(len(data), (batch_size,))]
        loss = loss_simple(sched, model, x0)
        opt.zero_grad(); loss.backward(); opt.step()
        hist.append(loss.item())
        if log_every and step % log_every == 0:
            print(f"step {step}: loss {loss.item():.4f}")
    return hist
