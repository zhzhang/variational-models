import math

import pytest
import torch
from scipy import integrate

DATA_VAR = 0.5


def analytic_loss(lmax=10.0, lmin=-10.0, var=DATA_VAR):
    """1/2 * int_{SNR_min}^{SNR_max} mmse(v) dv, mmse(v) = var / (1 + var v) for 1-D Gaussian data.
    Depends only on the endpoints, not on the schedule in between."""
    return 0.5 * integrate.quad(lambda v: var / (1 + var * v), math.exp(lmin), math.exp(lmax))[0]


@pytest.mark.parametrize("schedule", ["linear_logsnr", "cosine_logsnr"])
def test_continuous_loss_matches_analytic_and_is_schedule_invariant(impl, schedule):
    m = impl("m8_continuous")
    torch.manual_seed(0)
    x = math.sqrt(DATA_VAR) * torch.randn(400_000, 1)
    t = (torch.arange(400_000) + torch.rand(400_000)) / 400_000  # stratified t
    loss = m.continuous_diffusion_loss(x, m.gaussian_xhat(DATA_VAR), getattr(m, schedule), t=t)
    assert loss.mean().item() == pytest.approx(analytic_loss(), rel=0.03)


def test_schedules_share_endpoints(impl):
    m = impl("m8_continuous")
    ends = torch.tensor([0.0, 1.0])
    assert torch.allclose(m.cosine_logsnr(ends), torch.tensor([10.0, -10.0]), atol=1e-4)
    assert torch.allclose(m.linear_logsnr(ends), torch.tensor([10.0, -10.0]))


def test_discrete_loss_approaches_continuous(impl):
    m = impl("m8_continuous")
    torch.manual_seed(0)
    x = math.sqrt(DATA_VAR) * torch.randn(400_000, 1)
    xhat = m.gaussian_xhat(DATA_VAR)
    target = analytic_loss()
    err = {T: abs(m.discrete_diffusion_loss(x, xhat, m.linear_logsnr, T).mean().item() - target)
           for T in (2, 1000)}
    assert err[1000] < 0.05 * target
    # With very few steps the discrete loss is larger (it is a looser bound).
    assert m.discrete_diffusion_loss(x, xhat, m.linear_logsnr, 2).mean().item() > target


def test_monotone_schedule_is_monotone_with_fixed_endpoints(impl):
    m = impl("m8_continuous")
    sched = m.MonotoneLogSNR()
    t = torch.linspace(0, 1, 101)
    lam = sched(t)
    assert torch.all(lam[1:] <= lam[:-1] + 1e-5)
    assert lam[0].item() == pytest.approx(10.0, abs=1e-4) and lam[-1].item() == pytest.approx(-10.0, abs=1e-4)


def test_vp_marginal_matches_simulated_sde(impl):
    m = impl("m8_continuous")
    torch.manual_seed(0)
    x = torch.full((50_000, 1), 2.0)
    steps, T = 1000, 0.4
    dt = T / steps
    for i in range(steps):
        b = m.vp_beta(torch.tensor(i * dt))
        x = x - 0.5 * b * x * dt + b.sqrt() * math.sqrt(dt) * torch.randn_like(x)
    mt, st = m.vp_marginal(torch.tensor(T))
    assert x.mean().item() == pytest.approx(2.0 * mt.item(), abs=0.02)
    assert x.std().item() == pytest.approx(st.item(), abs=0.02)


GMM = dict(weights=torch.tensor([0.25, 0.75]), means=torch.tensor([[-2.0, 0.0], [2.0, 1.0]]), var=0.05)


@pytest.mark.parametrize("sampler", ["reverse_sde_sample", "pf_ode_sample"])
def test_sde_and_ode_samplers_reproduce_mixture(impl, sampler):
    m = impl("m8_continuous")
    score = lambda x, t: m.vp_gmm_score(x, t, **GMM)
    x = getattr(m, sampler)(score, (10_000, 2), generator=torch.Generator().manual_seed(0))
    right = x[:, 0] > 0
    assert right.float().mean().item() == pytest.approx(0.75, abs=0.02)
    assert torch.allclose(x[right].mean(0), torch.tensor([2.0, 1.0]), atol=0.05)


def test_pf_ode_likelihood_is_exact_for_gaussian_data(impl):
    m = impl("m8_continuous")
    mean, var = torch.tensor([[0.5, -0.5]]), 0.3
    score = lambda x, t: m.vp_gmm_score(x, t, torch.tensor([1.0]), mean, var)
    x0 = mean + math.sqrt(var) * torch.randn(20, 2)
    ll = m.pf_ode_log_likelihood(score, x0, steps=100)
    exact = (-0.5 * (x0 - mean) ** 2 / var - 0.5 * math.log(2 * math.pi * var)).sum(1)
    assert torch.allclose(ll, exact, atol=0.02)


def test_hutchinson_is_unbiased(impl):
    m = impl("m8_continuous")
    A = torch.randn(5, 5)
    v = lambda x, t: torch.tanh(x @ A.T)
    x = torch.randn(1, 5).repeat(20_000, 1)
    t = torch.zeros(20_000)
    _, exact = m.exact_divergence(v, x[:1], t[:1])
    _, est = m.hutchinson_divergence(v, x, t, n_probes=1)
    assert est.mean().item() == pytest.approx(exact.item(), abs=4 * est.std().item() / math.sqrt(20_000))


def test_dsm_is_minimised_by_true_score(impl):
    m = impl("m8_continuous")
    torch.manual_seed(0)
    x0 = GMM["means"][torch.multinomial(GMM["weights"], 50_000, True)] + math.sqrt(GMM["var"]) * torch.randn(50_000, 2)
    t = torch.rand(50_000) * 0.999 + 0.001
    true = lambda x, t: m.vp_gmm_score(x, t, **GMM)
    biased = lambda x, t: 1.1 * m.vp_gmm_score(x, t, **GMM)
    torch.manual_seed(1); l_true = m.dsm_loss(true, x0, t)
    torch.manual_seed(1); l_bias = m.dsm_loss(biased, x0, t)
    assert l_true < l_bias
