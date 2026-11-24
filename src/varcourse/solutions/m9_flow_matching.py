"""Module 9 - Flow matching, its link to diffusion, and classifier-free guidance.

Path convention (rectified flow / SD3): x_t = (1 - t) x0 + t eps, t in [0, 1];
t = 0 is data, t = 1 is noise. The conditional velocity is dx_t/dt = eps - x0.
Sampling integrates dx/dt = v(x, t) from t = 1 down to t = 0.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn

from .m7_ddpm import timestep_embedding


def interpolate(x0, eps, t):
    # >>> SOLUTION
    t = t.view(-1, *([1] * (x0.dim() - 1)))
    return (1 - t) * x0 + t * eps
    # <<< SOLUTION


def cfm_loss(v_model, x0, t=None, eps=None):
    """Conditional flow matching loss E || v(x_t, t) - (eps - x0) ||^2 (mean over batch)."""
    B = x0.shape[0]
    t = torch.rand(B) if t is None else t
    eps = torch.randn_like(x0) if eps is None else eps
    # >>> SOLUTION
    xt = interpolate(x0, eps, t)
    return ((v_model(xt, t) - (eps - x0)) ** 2).flatten(1).sum(1).mean()
    # <<< SOLUTION


def gmm_velocity(x, t, weights, means, var):
    """Exact marginal velocity u_t(x) = E[eps - x0 | x_t = x] for x0 ~ sum_k w_k N(mu_k, var I)."""
    # >>> SOLUTION
    t = t.view(-1, 1)
    a, s2_noise = 1 - t, t ** 2
    v_k = a ** 2 * var + s2_noise                       # (B, 1) marginal variance per component
    diff = x[:, None, :] - a[:, None] * means[None]      # (B, K, d)
    logits = torch.log(weights)[None] - 0.5 * (diff ** 2).sum(-1) / v_k - 0.5 * x.shape[1] * torch.log(v_k)
    r = torch.softmax(logits, -1)[..., None]
    # Gaussian conditioning within component k: Cov(x0, x_t) = a var, Cov(eps, x_t) = t.
    e_x0 = means[None] + (a * var / v_k)[:, None] * diff
    e_eps = (t / v_k)[:, None] * diff
    return (r * (e_eps - e_x0)).sum(1)
    # <<< SOLUTION


@torch.no_grad()
def euler_sample(v_fn, shape, steps=100, generator=None, return_trajectory=False):
    x = torch.randn(shape, generator=generator)
    traj = [x]
    ts = torch.linspace(1.0, 0.0, steps + 1)
    for i in range(steps):
        tt = torch.full((shape[0],), float(ts[i]))
        # >>> SOLUTION
        x = x + (ts[i + 1] - ts[i]) * v_fn(x, tt)
        # <<< SOLUTION
        if return_trajectory:
            traj.append(x)
    return (x, traj) if return_trajectory else x


# --- Equivalences with diffusion ---------------------------------------------------

def equivalent_logsnr(t):
    """alpha_t = 1 - t, sigma_t = t  =>  log SNR = 2 log((1 - t) / t)."""
    return 2 * torch.log((1 - t) / t)


def velocity_from_eps(xt, t, eps_hat):
    """Given an eps prediction at x_t: x0_hat = (x_t - t eps_hat) / (1 - t), v = eps_hat - x0_hat."""
    # >>> SOLUTION
    t = t.view(-1, *([1] * (xt.dim() - 1)))
    x0_hat = (xt - t * eps_hat) / (1 - t)
    return eps_hat - x0_hat
    # <<< SOLUTION


def velocity_from_x0(xt, t, x0_hat):
    # >>> SOLUTION
    t = t.view(-1, *([1] * (xt.dim() - 1)))
    eps_hat = (xt - (1 - t) * x0_hat) / t
    return eps_hat - x0_hat
    # <<< SOLUTION


# --- Classifier-free guidance -----------------------------------------------------

def cfg_combine(pred_uncond, pred_cond, w):
    """Guided prediction (1 - w) uncond + w cond = uncond + w (cond - uncond).

    w = 0: unconditional, w = 1: conditional, w > 1: sharpened toward p(x) p(c | x)^w.
    Works for eps, score, or velocity predictions because each is affine in the score.
    """
    # >>> SOLUTION
    return pred_uncond + w * (pred_cond - pred_uncond)
    # <<< SOLUTION


# --- Network ------------------------------------------------------------------

class VelocityMLP(nn.Module):
    def __init__(self, dim=2, hidden=256, t_dim=64):
        super().__init__()
        self.t_dim = t_dim
        self.net = nn.Sequential(nn.Linear(dim + t_dim, hidden), nn.SiLU(), nn.Linear(hidden, hidden), nn.SiLU(),
                                 nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, dim))

    def forward(self, x, t):
        return self.net(torch.cat([x, timestep_embedding(t * 1000, self.t_dim)], -1))


def train_flow_matching(model, data, steps=2000, batch_size=256, lr=1e-3):
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    hist = []
    for _ in range(steps):
        x0 = data[torch.randint(len(data), (batch_size,))]
        loss = cfm_loss(model, x0)
        opt.zero_grad(); loss.backward(); opt.step()
        hist.append(loss.item())
    return hist


def trajectory_straightness(traj):
    """Ratio of end-to-end displacement to path length (1 = perfectly straight), averaged."""
    traj = torch.stack(traj)
    path = (traj[1:] - traj[:-1]).norm(dim=-1).sum(0)
    chord = (traj[-1] - traj[0]).norm(dim=-1)
    return float((chord / path.clamp(min=1e-12)).mean())
