import math

import pytest
import torch


@pytest.fixture
def sched(impl):
    return impl("m7_ddpm").Schedule(T=200, kind="linear")


def test_closed_form_marginal_matches_iterated_forward_process(impl, sched):
    m = impl("m7_ddpm")
    x0 = torch.full((100_000, 1), 1.7)
    x = x0.clone()
    for t in range(1, 51):
        b = sched.betas[t - 1].float()
        x = (1 - b).sqrt() * x + b.sqrt() * torch.randn_like(x)
    xt = m.q_sample(sched, x0, torch.full((100_000,), 50), torch.randn_like(x0))
    assert abs(x.mean() - xt.mean()) < 0.01 and abs(x.var() - xt.var()) < 0.01
    ab = sched.alpha_bar[49].item()
    assert xt.mean().item() == pytest.approx(math.sqrt(ab) * 1.7, abs=0.01)


def test_posterior_matches_gaussian_conditioning(impl, sched):
    """q(x_{t-1}|x_t,x_0) from the joint Gaussian of (x_{t-1}, x_t) given x_0."""
    m = impl("m7_ddpm")
    t = 37
    x0, xt = torch.tensor([[0.8]]), torch.tensor([[-0.3]])
    ab_prev = sched.alpha_bar[t - 2].item()
    alpha = sched.alphas[t - 1].item()
    # x_{t-1} ~ N(sqrt(ab_prev) x0, 1-ab_prev); x_t = sqrt(alpha) x_{t-1} + sqrt(1-alpha) e
    var_prev = 1 - ab_prev
    cov = math.sqrt(alpha) * var_prev
    var_t = alpha * var_prev + (1 - alpha)
    mean_t = math.sqrt(alpha) * math.sqrt(ab_prev) * 0.8
    exp_mean = math.sqrt(ab_prev) * 0.8 + cov / var_t * (-0.3 - mean_t)
    exp_var = var_prev - cov ** 2 / var_t
    mean, var = m.q_posterior(sched, x0, xt, torch.tensor([t]))
    assert mean.item() == pytest.approx(exp_mean, rel=1e-5)
    assert var.item() == pytest.approx(exp_var, rel=1e-5)


def test_parameterisations_round_trip(impl, sched):
    m = impl("m7_ddpm")
    x0, eps = torch.randn(16, 3), torch.randn(16, 3)
    t = torch.randint(1, sched.T + 1, (16,))
    xt = m.q_sample(sched, x0, t, eps)
    assert torch.allclose(m.eps_to_x0(sched, xt, t, eps), x0, atol=1e-4)
    assert torch.allclose(m.x0_to_eps(sched, xt, t, x0), eps, atol=1e-3)
    # The true posterior mean equals p_mean_from_eps with the true noise.
    assert torch.allclose(m.q_posterior(sched, x0, xt, t)[0], m.p_mean_from_eps(sched, xt, t, eps), atol=1e-4)


def test_tweedie_with_exact_score_for_gaussian_data(impl, sched):
    m = impl("m7_ddpm")
    mu, s2 = 2.0, 0.25
    t = torch.full((5,), 60)
    xt = torch.randn(5, 1)
    eps = m.gmm_eps(sched, xt, t, torch.tensor([1.0]), torch.tensor([[mu]]), s2)
    x0_hat = m.tweedie_x0(sched, xt, t, m.eps_to_score(sched, t, eps, xt))
    ab = sched.alpha_bar[59].item()
    exact = mu + math.sqrt(ab) * s2 / (ab * s2 + 1 - ab) * (xt - math.sqrt(ab) * mu)
    assert torch.allclose(x0_hat, exact, atol=1e-4)


@pytest.mark.parametrize("sampler", ["ancestral", "ddim"])
def test_samplers_with_exact_eps_recover_data_distribution(impl, sched, sampler):
    m = impl("m7_ddpm")
    w, mus, var = torch.tensor([0.3, 0.7]), torch.tensor([[-2.0], [2.0]]), 0.1
    eps_fn = lambda x, t: m.gmm_eps(sched, x, t, w, mus, var)
    g = torch.Generator().manual_seed(0)
    if sampler == "ancestral":
        x = m.ancestral_sample(sched, eps_fn, (20_000, 1), generator=g)
    else:
        x = m.ddim_sample(sched, eps_fn, (20_000, 1), n_steps=100, generator=g)
    frac_right = (x > 0).float().mean().item()
    assert frac_right == pytest.approx(0.7, abs=0.02)
    right = x[x > 0]
    assert right.mean().item() == pytest.approx(2.0, abs=0.05)
    assert right.var().item() == pytest.approx(0.1, rel=0.2)


def test_vlb_upper_bounds_nll_and_gap_shrinks_with_T(impl):
    """With the exact noise predictor the only slack is discretisation (and the fixed
    reverse variance), so the bound holds and tightens as T grows."""
    m = impl("m7_ddpm")
    mu, s2 = 0.5, 0.09
    x0 = mu + math.sqrt(s2) * torch.randn(4000, 1)
    nll = (0.5 * math.log(2 * math.pi * s2) + (x0 - mu) ** 2 / (2 * s2)).mean().item()
    gaps = []
    for T in (50, 500):
        sched = m.Schedule(T=T)
        eps_fn = lambda x, t: m.gmm_eps(sched, x, t, torch.tensor([1.0]), torch.tensor([[mu]]), s2)
        nelbo = m.vlb_terms(sched, eps_fn, x0).sum(1).mean().item()
        assert nelbo >= nll - 0.02
        gaps.append(nelbo - nll)
    assert gaps[1] < 0.6 * gaps[0]


def test_loss_simple_is_zero_for_oracle_on_point_mass(impl, sched):
    m = impl("m7_ddpm")
    x0 = torch.zeros(64, 2)
    # For x0 = 0 exactly, eps = x_t / sqrt(1 - abar_t).
    oracle = lambda xt, t: xt / (1 - sched.at("alpha_bar", t)).sqrt()[:, None]
    assert m.loss_simple(sched, oracle, x0).item() == pytest.approx(0.0, abs=1e-6)


@pytest.mark.slow
def test_mlp_denoiser_learns_eight_gaussians(impl):
    m = impl("m7_ddpm")
    torch.manual_seed(0)
    sched = m.Schedule(T=100)
    data, centers = m.eight_gaussians(20_000)
    model = m.MLPDenoiser(2, hidden=128, T=100)
    hist = m.train_denoiser(sched, model, data, steps=1500, batch_size=512, lr=2e-3)
    assert sum(hist[-100:]) / 100 < 0.6 * sum(hist[:100]) / 100
    x = m.ancestral_sample(sched, lambda x, t: model(x, t), (2000, 2))
    dist = torch.cdist(x, centers).min(1).values
    assert (dist < 1.0).float().mean() > 0.8


def test_tiny_unet_shapes(impl):
    m = impl("m7_ddpm")
    net = m.TinyUNet(ch=32, n_classes=10)
    x = torch.randn(3, 1, 28, 28)
    assert net(x, torch.tensor([1, 50, 999]), torch.tensor([0, 3, 10])).shape == x.shape
