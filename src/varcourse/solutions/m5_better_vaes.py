"""Module 5 - IWAE bounds, beta-VAE, VQ-VAE, and a two-layer hierarchical ELBO."""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def iwae_bound_from_log_weights(log_w):
    """L_K = log (1/K) sum_k w_k, computed stably. log_w has shape (K, ...)."""
    # >>> SOLUTION
    return torch.logsumexp(log_w, 0) - math.log(log_w.shape[0])
    # <<< SOLUTION


def iwae_loss(model, x, K):
    """Negative mean IWAE bound for a model exposing ``log_weights(x, K)`` (e.g. m4_vae.VAE)."""
    return -iwae_bound_from_log_weights(model.log_weights(x, K)).mean()


# --- A toy model where log p(x) is known --------------------------------------
# p(z) = N(0, 1), p(x | z) = N(z, 1)  =>  p(x) = N(0, 2), p(z | x) = N(x/2, 1/2).

def toy_log_px(x):
    return -0.5 * math.log(2 * math.pi * 2) - x ** 2 / 4


def toy_log_weights(x, K, n_rep, q_mean_coef=0.5, q_var=0.5, generator=None):
    """log p(x, z) - log q(z | x) for q(z|x) = N(a x, s2); shape (K, n_rep)."""
    z = q_mean_coef * x + math.sqrt(q_var) * torch.randn(K, n_rep, generator=generator, dtype=torch.float64)
    log_pz = -0.5 * math.log(2 * math.pi) - z ** 2 / 2
    log_px_z = -0.5 * math.log(2 * math.pi) - (x - z) ** 2 / 2
    log_q = -0.5 * math.log(2 * math.pi * q_var) - (z - q_mean_coef * x) ** 2 / (2 * q_var)
    return log_pz + log_px_z - log_q


def toy_iwae_bound(x, K, n_rep=20_000, **q):
    return float(iwae_bound_from_log_weights(toy_log_weights(x, K, n_rep, **q)).mean())


# --- beta-VAE -----------------------------------------------------------------

def beta_vae_loss(rec, kl, beta):
    """Negative beta-ELBO: -(E[log p(x|z)] - beta KL). Inputs are per-example tensors."""
    # >>> SOLUTION
    return -(rec - beta * kl).mean()
    # <<< SOLUTION


# --- VQ-VAE ------------------------------------------------------------------

class VectorQuantizer(nn.Module):
    """Nearest-neighbour codebook lookup with a straight-through gradient."""

    def __init__(self, num_codes=64, dim=16, beta=0.25):
        super().__init__()
        self.codebook = nn.Embedding(num_codes, dim)
        self.codebook.weight.data.uniform_(-1 / num_codes, 1 / num_codes)
        self.beta = beta

    def forward(self, z_e):
        """z_e: (..., dim). Returns (z_q_st, indices, codebook_loss, commitment_loss)."""
        # >>> SOLUTION
        flat = z_e.reshape(-1, z_e.shape[-1])
        d = (flat ** 2).sum(1, keepdim=True) - 2 * flat @ self.codebook.weight.T + (self.codebook.weight ** 2).sum(1)
        idx = d.argmin(1)
        z_q = self.codebook(idx).view_as(z_e)
        codebook_loss = F.mse_loss(z_q, z_e.detach())
        commitment_loss = self.beta * F.mse_loss(z_e, z_q.detach())
        z_q_st = z_e + (z_q - z_e).detach()
        return z_q_st, idx.view(z_e.shape[:-1]), codebook_loss, commitment_loss
        # <<< SOLUTION


class VQVAE(nn.Module):
    """A small MLP VQ-VAE that splits the latent into ``n_tokens`` codebook slots."""

    def __init__(self, x_dim=784, n_tokens=8, code_dim=16, num_codes=64, hidden=400):
        super().__init__()
        self.n_tokens, self.code_dim = n_tokens, code_dim
        self.enc = nn.Sequential(nn.Linear(x_dim, hidden), nn.ReLU(), nn.Linear(hidden, n_tokens * code_dim))
        self.vq = VectorQuantizer(num_codes, code_dim)
        self.dec = nn.Sequential(nn.Linear(n_tokens * code_dim, hidden), nn.ReLU(), nn.Linear(hidden, x_dim))

    def forward(self, x):
        z_e = self.enc(x).view(-1, self.n_tokens, self.code_dim)
        z_q, idx, cb, cm = self.vq(z_e)
        logits = self.dec(z_q.reshape(len(x), -1))
        rec = F.binary_cross_entropy_with_logits(logits, x, reduction="none").sum(-1).mean()
        return rec + cb + cm, logits, idx


# --- Two-layer hierarchical VAE ELBO --------------------------------------------

def hierarchical_elbo_terms(log_px_z1, log_pz1_z2, log_pz2, log_qz1_x, log_qz2_z1):
    """For p(z2)p(z1|z2)p(x|z1) and bottom-up q(z1|x)q(z2|z1), all evaluated at one sample.

    Returns (elbo, reconstruction, kl_z1, kl_z2) as single-sample estimates:
        ELBO = log p(x|z1) - [log q(z1|x) - log p(z1|z2)] - [log q(z2|z1) - log p(z2)]
    """
    # >>> SOLUTION
    kl1 = log_qz1_x - log_pz1_z2
    kl2 = log_qz2_z1 - log_pz2
    return log_px_z1 - kl1 - kl2, log_px_z1, kl1, kl2
    # <<< SOLUTION
