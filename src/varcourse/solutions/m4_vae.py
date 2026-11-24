"""Module 4 - Variational autoencoders (Bernoulli decoder, Gaussian encoder)."""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def kl_std_normal(mu, logvar):
    """KL(N(mu, diag exp(logvar)) || N(0, I)), summed over the last dim."""
    # >>> SOLUTION
    return 0.5 * (mu ** 2 + logvar.exp() - 1.0 - logvar).sum(-1)
    # <<< SOLUTION


def reparameterize(mu, logvar, n_samples: int | None = None):
    """Draw z = mu + sigma * eps. With n_samples, returns shape (n_samples, *mu.shape)."""
    # >>> SOLUTION
    std = (0.5 * logvar).exp()
    shape = mu.shape if n_samples is None else (n_samples, *mu.shape)
    return mu + std * torch.randn(shape, dtype=mu.dtype, device=mu.device)
    # <<< SOLUTION


def bernoulli_log_likelihood(x, logits):
    """log p(x | z) for binary/[0,1] pixels, summed over pixels (last dim)."""
    # >>> SOLUTION
    return -F.binary_cross_entropy_with_logits(logits, x.expand_as(logits), reduction="none").sum(-1)
    # <<< SOLUTION


def log_normal(z, mu, logvar):
    return (-0.5 * (math.log(2 * math.pi) + logvar + (z - mu) ** 2 / logvar.exp())).sum(-1)


class VAE(nn.Module):
    def __init__(self, x_dim=784, z_dim=16, hidden=400):
        super().__init__()
        self.z_dim = z_dim
        self.enc = nn.Sequential(nn.Linear(x_dim, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU())
        self.enc_mu = nn.Linear(hidden, z_dim)
        self.enc_logvar = nn.Linear(hidden, z_dim)
        self.dec = nn.Sequential(nn.Linear(z_dim, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU(),
                                 nn.Linear(hidden, x_dim))

    def encode(self, x):
        h = self.enc(x)
        return self.enc_mu(h), self.enc_logvar(h)

    def decode(self, z):
        return self.dec(z)  # Bernoulli logits

    def elbo(self, x, beta: float = 1.0):
        """Return (elbo, reconstruction, kl), each of shape (batch,). One-sample estimate."""
        # >>> SOLUTION
        mu, logvar = self.encode(x)
        z = reparameterize(mu, logvar)
        rec = bernoulli_log_likelihood(x, self.decode(z))
        kl = kl_std_normal(mu, logvar)
        return rec - beta * kl, rec, kl
        # <<< SOLUTION

    def log_weights(self, x, K: int):
        """Importance log-weights log p(x, z_k) - log q(z_k | x), shape (K, batch)."""
        # >>> SOLUTION
        mu, logvar = self.encode(x)
        z = reparameterize(mu, logvar, K)
        log_px_z = bernoulli_log_likelihood(x, self.decode(z))
        log_pz = log_normal(z, torch.zeros_like(z), torch.zeros_like(z))
        log_qz = log_normal(z, mu, logvar)
        return log_px_z + log_pz - log_qz
        # <<< SOLUTION

    @torch.no_grad()
    def sample(self, n):
        return torch.sigmoid(self.decode(torch.randn(n, self.z_dim)))


@torch.no_grad()
def importance_sampled_log_px(model: VAE, x, K=500, chunk=100):
    """log p(x) ~= logsumexp_k w_k - log K. Returns shape (batch,)."""
    # >>> SOLUTION
    lw = torch.cat([model.log_weights(x, min(chunk, K - i)) for i in range(0, K, chunk)], 0)
    return torch.logsumexp(lw, 0) - math.log(K)
    # <<< SOLUTION


def active_units(model: VAE, x, threshold=1e-2):
    """Burda et al.'s metric: number of latent dims with Cov_x(E_q[z]) > threshold."""
    with torch.no_grad():
        mu, _ = model.encode(x)
    return int((mu.var(0) > threshold).sum())


def train_vae(model: VAE, data, epochs=5, batch_size=128, lr=1e-3, beta=1.0, log_every=0):
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    history = []
    for epoch in range(epochs):
        perm = torch.randperm(len(data))
        tot = 0.0
        for i in range(0, len(data), batch_size):
            x = data[perm[i:i + batch_size]]
            elbo, rec, kl = model.elbo(x, beta)
            loss = -elbo.mean()
            opt.zero_grad(); loss.backward(); opt.step()
            tot += float(elbo.detach().sum())
        history.append(tot / len(data))
        if log_every and epoch % log_every == 0:
            print(f"epoch {epoch}: ELBO {history[-1]:.2f} nats")
    return history


def synthetic_binary_data(n=2000, x_dim=64, n_prototypes=4, flip=0.05, seed=0):
    """Noisy copies of a few random binary prototypes: a tiny stand-in for MNIST."""
    g = torch.Generator().manual_seed(seed)
    protos = (torch.rand(n_prototypes, x_dim, generator=g) < 0.5).float()
    idx = torch.randint(n_prototypes, (n,), generator=g)
    noise = (torch.rand(n, x_dim, generator=g) < flip).float()
    return (protos[idx] + noise) % 2, idx
