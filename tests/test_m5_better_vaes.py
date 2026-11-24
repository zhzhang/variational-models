import math

import pytest
import torch


def test_iwae_bound_is_stable_log_mean_exp(impl):
    m = impl("m5_better_vaes")
    lw = torch.tensor([[-1000.0], [-1001.0]])
    expected = -1000.0 + math.log((1 + math.exp(-1)) / 2)
    assert m.iwae_bound_from_log_weights(lw).item() == pytest.approx(expected)


def test_iwae_bounds_increase_with_K_and_stay_below_log_px(impl):
    m = impl("m5_better_vaes")
    torch.manual_seed(0)
    x = 1.5
    q = dict(q_mean_coef=0.2, q_var=1.5)  # deliberately poor posterior
    bounds = [m.toy_iwae_bound(x, K, n_rep=20_000, **q) for K in (1, 5, 50)]
    log_px = m.toy_log_px(x)
    assert bounds[0] < bounds[1] < bounds[2] < log_px + 1e-3
    assert log_px - bounds[2] < 0.25 * (log_px - bounds[0])


def test_exact_posterior_makes_bound_tight(impl):
    m = impl("m5_better_vaes")
    x = -0.8
    lw = m.toy_log_weights(x, K=1, n_rep=1000)  # default q is the true posterior N(x/2, 1/2)
    assert torch.allclose(lw, torch.full_like(lw, m.toy_log_px(x)), atol=1e-10)


def test_beta_vae_loss(impl):
    m = impl("m5_better_vaes")
    rec, kl = torch.tensor([-10.0, -12.0]), torch.tensor([2.0, 4.0])
    assert m.beta_vae_loss(rec, kl, 1.0).item() == pytest.approx(14.0)
    assert m.beta_vae_loss(rec, kl, 4.0).item() == pytest.approx(23.0)


def test_vector_quantizer_picks_nearest_code_and_passes_gradient(impl):
    m = impl("m5_better_vaes")
    vq = m.VectorQuantizer(num_codes=5, dim=3)
    z_e = torch.randn(4, 2, 3, requires_grad=True)
    z_q, idx, cb, cm = vq(z_e)
    dists = torch.cdist(z_e.detach().reshape(-1, 3), vq.codebook.weight.detach())
    assert torch.equal(idx.reshape(-1), dists.argmin(1))
    assert torch.allclose(z_q.detach(), vq.codebook.weight[idx].detach())
    (z_q.sum() + cb + cm).backward()
    assert vq.codebook.weight.grad is not None and vq.codebook.weight.grad.abs().sum() > 0
    # Straight-through: d(sum z_q)/dz_e is exactly 1, plus the commitment-loss gradient.
    z_e2 = z_e.detach().clone().requires_grad_(True)
    vq(z_e2)[0].sum().backward()
    assert torch.allclose(z_e2.grad, torch.ones_like(z_e2))


def test_hierarchical_elbo_terms_sum(impl):
    m = impl("m5_better_vaes")
    vals = [torch.tensor(v) for v in (-5.0, -1.0, -2.0, -0.5, -1.5)]
    elbo, rec, kl1, kl2 = m.hierarchical_elbo_terms(*vals)
    assert kl1.item() == pytest.approx(-0.5 - (-1.0))
    assert kl2.item() == pytest.approx(-1.5 - (-2.0))
    assert elbo.item() == pytest.approx(-5.0 - 0.5 - 0.5)


@pytest.mark.slow
def test_iwae_training_step_runs(impl):
    m5, m4 = impl("m5_better_vaes"), impl("m4_vae")
    model = m4.VAE(x_dim=20, z_dim=3, hidden=32)
    x = (torch.rand(32, 20) < 0.5).float()
    opt = torch.optim.Adam(model.parameters(), 1e-2)
    l0 = m5.iwae_loss(model, x, 10).item()
    for _ in range(100):
        loss = m5.iwae_loss(model, x, 10)
        opt.zero_grad(); loss.backward(); opt.step()
    assert loss.item() < l0
