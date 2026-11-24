# EXERCISE FILE - generated from src/varcourse/solutions/capstone.py.
# Fill in every `raise NotImplementedError`, then run:
#     uv run pytest --impl=exercises tests/test_capstone.py
"""Capstone - a miniature latent diffusion model built from course parts.

Stage 1: a KL-regularised convolutional autoencoder (a VAE with a tiny KL weight).
Stage 2: class-conditional flow matching on the frozen latents, with label dropout so a
single network gives both conditional and unconditional predictions.
Stage 3: classifier-free guided sampling, then decoding.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .m4_vae import kl_std_normal, reparameterize
from .m7_ddpm import ResBlock, timestep_embedding
from .m9_flow_matching import cfg_combine, cfm_loss


class ConvKLAutoencoder(nn.Module):
    """28x28x1 -> 4x7x7 latent -> 28x28x1. Bernoulli decoder."""

    def __init__(self, ch=32, z_ch=4):
        super().__init__()
        self.enc = nn.Sequential(nn.Conv2d(1, ch, 3, 1, 1), nn.SiLU(), nn.Conv2d(ch, ch, 4, 2, 1), nn.SiLU(),
                                 nn.Conv2d(ch, 2 * ch, 4, 2, 1), nn.SiLU(), nn.Conv2d(2 * ch, 2 * z_ch, 3, 1, 1))
        self.dec = nn.Sequential(nn.Conv2d(z_ch, 2 * ch, 3, 1, 1), nn.SiLU(), nn.ConvTranspose2d(2 * ch, ch, 4, 2, 1),
                                 nn.SiLU(), nn.ConvTranspose2d(ch, ch, 4, 2, 1), nn.SiLU(), nn.Conv2d(ch, 1, 3, 1, 1))

    def encode(self, x):
        mu, logvar = self.enc(x).chunk(2, dim=1)
        return mu, logvar.clamp(-30, 20)

    def decode(self, z):
        return self.dec(z)

    def loss(self, x, kl_weight=1e-6):
        """Negative (kl_weight-weighted) ELBO per batch, plus its parts."""
        mu, logvar = self.encode(x)
        z = reparameterize(mu, logvar)
        rec = F.binary_cross_entropy_with_logits(self.decode(z), x, reduction="none").flatten(1).sum(1)
        kl = kl_std_normal(mu.flatten(1), logvar.flatten(1))
        return (rec + kl_weight * kl).mean(), rec.mean(), kl.mean()


class LatentVelocityNet(nn.Module):
    """Class-conditional velocity network on 4x7x7 latents. Label index n_classes means 'no label'."""

    def __init__(self, z_ch=4, ch=64, t_dim=128, n_classes=10):
        super().__init__()
        self.t_dim, self.n_classes = t_dim, n_classes
        self.t_mlp = nn.Sequential(nn.Linear(t_dim, t_dim), nn.SiLU(), nn.Linear(t_dim, t_dim))
        self.y_emb = nn.Embedding(n_classes + 1, t_dim)
        self.inp = nn.Conv2d(z_ch, ch, 3, padding=1)
        self.blocks = nn.ModuleList([ResBlock(ch, t_dim) for _ in range(4)])
        self.out = nn.Sequential(nn.GroupNorm(8, ch), nn.SiLU(), nn.Conv2d(ch, z_ch, 3, padding=1))

    def forward(self, z, t, y):
        emb = self.t_mlp(timestep_embedding(t * 1000, self.t_dim)) + self.y_emb(y)
        h = self.inp(z)
        for b in self.blocks:
            h = b(h, emb)
        return self.out(h)


def drop_labels(y, n_classes, p_uncond=0.1, generator=None):
    """Replace each label by the null token with probability p_uncond."""
    mask = torch.rand(y.shape, generator=generator) < p_uncond
    return torch.where(mask, torch.full_like(y, n_classes), y)


def latent_fm_loss(net, z0, y, p_uncond=0.1):
    y_in = drop_labels(y, net.n_classes, p_uncond)
    return cfm_loss(lambda zt, t: net(zt, t, y_in), z0)


@torch.no_grad()
def guided_sample(net, y, w, shape, steps=50, generator=None):
    """Euler integration of the CFG velocity from t=1 (noise) to t=0."""
    z = torch.randn((len(y), *shape), generator=generator)
    null = torch.full_like(y, net.n_classes)
    ts = torch.linspace(1.0, 0.0, steps + 1)
    for i in range(steps):
        tt = torch.full((len(y),), float(ts[i]))
        v = cfg_combine(net(z, tt, null), net(z, tt, y), w)
        z = z + (ts[i + 1] - ts[i]) * v
    return z


@torch.no_grad()
def encode_dataset(ae, data, batch=512, scale: float | None = None):
    """Encode with the posterior mean and rescale latents to unit std (as in Rombach et al.)."""
    zs = torch.cat([ae.encode(data[i:i + batch])[0] for i in range(0, len(data), batch)])
    scale = scale if scale is not None else float(1.0 / zs.std())
    return zs * scale, scale
