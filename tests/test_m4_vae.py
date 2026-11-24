import math

import pytest
import torch
from torch.distributions import Normal, kl_divergence


def test_kl_matches_torch_distributions(impl):
    m = impl("m4_vae")
    mu, logvar = torch.randn(5, 7), torch.randn(5, 7)
    ref = kl_divergence(Normal(mu, (0.5 * logvar).exp()), Normal(0.0, 1.0)).sum(-1)
    assert torch.allclose(m.kl_std_normal(mu, logvar), ref, atol=1e-5)


def test_reparameterize_moments_and_gradient(impl):
    m = impl("m4_vae")
    mu = torch.tensor([1.0, -2.0], requires_grad=True)
    logvar = torch.tensor([0.0, math.log(4.0)], requires_grad=True)
    z = m.reparameterize(mu, logvar, n_samples=200_000)
    assert z.shape == (200_000, 2)
    assert torch.allclose(z.mean(0), mu.detach(), atol=0.02)
    assert torch.allclose(z.var(0), torch.tensor([1.0, 4.0]), rtol=0.02)
    z.mean().backward()
    assert mu.grad is not None and logvar.grad is not None


def test_bernoulli_log_likelihood(impl):
    m = impl("m4_vae")
    x = torch.tensor([[1.0, 0.0]])
    logits = torch.tensor([[0.0, 0.0]])
    assert torch.allclose(m.bernoulli_log_likelihood(x, logits), torch.tensor([2 * math.log(0.5)]))


def test_elbo_decomposes_and_backprops_to_encoder(impl):
    m = impl("m4_vae")
    model = m.VAE(x_dim=20, z_dim=3, hidden=32)
    x = (torch.rand(8, 20) < 0.5).float()
    elbo, rec, kl = model.elbo(x)
    assert elbo.shape == (8,)
    assert torch.allclose(elbo, rec - kl)
    assert torch.all(kl >= 0)
    (-elbo.mean()).backward()
    assert model.enc_mu.weight.grad.abs().sum() > 0  # gradient reaches the encoder through z


def test_importance_sampling_bound_is_above_elbo(impl):
    m = impl("m4_vae")
    model = m.VAE(x_dim=20, z_dim=3, hidden=32)
    x = (torch.rand(16, 20) < 0.5).float()
    with torch.no_grad():
        elbo = torch.stack([model.elbo(x)[0] for _ in range(200)]).mean(0)
    log_px = m.importance_sampled_log_px(model, x, K=1000)
    assert torch.all(log_px >= elbo - 0.05)


@pytest.mark.slow
def test_training_improves_elbo_and_reconstructs(impl):
    m = impl("m4_vae")
    data, labels = m.synthetic_binary_data(n=2000, x_dim=64)
    model = m.VAE(x_dim=64, z_dim=4, hidden=128)
    hist = m.train_vae(model, data, epochs=15, lr=2e-3)
    assert hist[-1] > hist[0] + 10
    with torch.no_grad():
        mu, _ = model.encode(data[:200])
        recon = (torch.sigmoid(model.decode(mu)) > 0.5).float()
    assert (recon == data[:200]).float().mean() > 0.9
    assert m.active_units(model, data) >= 1
