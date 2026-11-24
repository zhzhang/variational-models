import math

import pytest
import torch

GMM = dict(weights=torch.tensor([0.4, 0.6]), means=torch.tensor([[-2.0, -1.0], [2.0, 1.5]]), var=0.04)


def _sample_gmm(n):
    k = torch.multinomial(GMM["weights"], n, True)
    return GMM["means"][k] + math.sqrt(GMM["var"]) * torch.randn(n, 2)


def test_interpolation_endpoints(impl):
    m = impl("m9_flow_matching")
    x0, eps = torch.randn(4, 3), torch.randn(4, 3)
    assert torch.allclose(m.interpolate(x0, eps, torch.zeros(4)), x0)
    assert torch.allclose(m.interpolate(x0, eps, torch.ones(4)), eps)


def test_exact_velocity_transports_noise_to_data(impl):
    m = impl("m9_flow_matching")
    v = lambda x, t: m.gmm_velocity(x, t, **GMM)
    x = m.euler_sample(v, (10_000, 2), steps=200, generator=torch.Generator().manual_seed(0))
    right = x[:, 0] > 0
    assert right.float().mean().item() == pytest.approx(0.6, abs=0.02)
    assert torch.allclose(x[right].mean(0), torch.tensor([2.0, 1.5]), atol=0.05)
    assert x[right].var(0).mean().item() == pytest.approx(0.04, rel=0.25)


def test_conditional_and_marginal_losses_differ_by_a_constant(impl):
    """Lipman et al. Thm 2: L_CFM(theta) - L_FM(theta) does not depend on theta."""
    m = impl("m9_flow_matching")
    torch.manual_seed(0)
    n = 200_000
    x0, eps, t = _sample_gmm(n), torch.randn(n, 2), torch.rand(n) * 0.98 + 0.01
    xt = m.interpolate(x0, eps, t)
    u = m.gmm_velocity(xt, t, **GMM)
    models = [lambda x, t: 0.3 * x, lambda x, t: -x + 1.0]
    cfm = [m.cfm_loss(f, x0, t, eps).item() for f in models]
    fm = [((f(xt, t) - u) ** 2).sum(1).mean().item() for f in models]
    assert (cfm[0] - fm[0]) == pytest.approx(cfm[1] - fm[1], rel=0.02)


def test_velocity_from_eps_and_x0_agree_with_exact_velocity(impl):
    m = impl("m9_flow_matching")
    torch.manual_seed(0)
    x0, eps, t = _sample_gmm(5), torch.randn(5, 2), torch.rand(5) * 0.9 + 0.05
    xt = m.interpolate(x0, eps, t)
    true_v = eps - x0
    assert torch.allclose(m.velocity_from_eps(xt, t, eps), true_v, atol=1e-5)
    assert torch.allclose(m.velocity_from_x0(xt, t, x0), true_v, atol=1e-5)


def test_equivalent_logsnr(impl):
    m = impl("m9_flow_matching")
    t = torch.tensor([0.5, 0.2])
    assert torch.allclose(m.equivalent_logsnr(t), torch.tensor([0.0, 2 * math.log(4.0)]))


def test_cfg_combine(impl):
    m = impl("m9_flow_matching")
    u, c = torch.tensor([1.0]), torch.tensor([3.0])
    assert m.cfg_combine(u, c, 0.0).item() == 1.0
    assert m.cfg_combine(u, c, 1.0).item() == 3.0
    assert m.cfg_combine(u, c, 2.0).item() == 5.0


@pytest.mark.slow
def test_learned_flow_matching_is_straighter_than_diffusion(impl):
    m9, m7 = impl("m9_flow_matching"), impl("m7_ddpm")
    torch.manual_seed(0)
    data = _sample_gmm(20_000)
    model = m9.VelocityMLP(2, hidden=128)
    hist = m9.train_flow_matching(model, data, steps=1500, batch_size=512, lr=2e-3)
    assert sum(hist[-100:]) < sum(hist[:100])
    x, traj = m9.euler_sample(model, (2000, 2), steps=20, return_trajectory=True)
    assert (torch.cdist(x, GMM["means"]).min(1).values < 0.8).float().mean() > 0.85
    # Compare with exact DDPM ancestral trajectories on the same data.
    sched = m7.Schedule(T=100)
    _, dtraj = m7.ancestral_sample(sched, lambda xx, t: m7.gmm_eps(sched, xx, t, **GMM), (2000, 2),
                                   return_trajectory=True)
    assert m9.trajectory_straightness(traj) > m9.trajectory_straightness(dtraj)
