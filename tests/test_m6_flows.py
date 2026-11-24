import math

import pytest
import torch
from torch.autograd.functional import jacobian


def _autograd_logdet(fn, z):
    return torch.stack([torch.linalg.slogdet(jacobian(lambda x: fn(x[None])[0][0], zi))[1] for zi in z])


def test_planar_invertibility_constraint(impl):
    m = impl("m6_flows")
    for _ in range(20):
        f = m.PlanarFlow(3)
        f.u.data = torch.randn(3) * 3
        f.w.data = torch.randn(3) * 3
        assert (f.w @ f.u_hat()).item() >= -1 - 1e-6


def test_planar_logdet_matches_autograd(impl):
    m = impl("m6_flows")
    f = m.PlanarFlow(3)
    f.u.data, f.w.data, f.b.data = torch.randn(3), torch.randn(3), torch.randn(1)
    z = torch.randn(6, 3)
    _, ld = f(z)
    assert torch.allclose(ld, _autograd_logdet(f, z), atol=1e-4)


def test_coupling_inverse_and_logdet(impl):
    m = impl("m6_flows")
    layer = m.AffineCoupling(4, torch.tensor([1, 0, 1, 0]))
    for p in layer.net.parameters():
        p.data.normal_(0, 0.5)
    x = torch.randn(10, 4)
    y, ld = layer(x)
    x_rec, ld_inv = layer.inverse(y)
    assert torch.allclose(x, x_rec, atol=1e-5)
    assert torch.allclose(ld, -ld_inv, atol=1e-5)
    assert torch.allclose(ld, _autograd_logdet(layer, x), atol=1e-4)


@pytest.mark.slow
def test_flow_vi_on_gaussian_target_reaches_log_normaliser(impl):
    """For an unnormalised Gaussian target, the max ELBO is log Z; a RealNVP should get close."""
    m = impl("m6_flows")
    torch.manual_seed(0)
    Sigma = torch.tensor([[1.0, 0.8], [0.8, 1.0]])
    P = torch.linalg.inv(Sigma)
    mean = torch.tensor([1.0, -1.0])
    log_target = lambda z: -0.5 * (((z - mean) @ P) * (z - mean)).sum(-1)  # unnormalised
    log_Z = math.log(2 * math.pi) + 0.5 * torch.logdet(Sigma).item()
    flow = m.realnvp(2, n_layers=4, hidden=32)
    hist = m.fit_flow(flow, log_target, steps=600, lr=5e-3)
    with torch.no_grad():
        final = torch.stack([m.flow_elbo(flow, log_target, n=4096) for _ in range(5)]).mean().item()
    assert final <= log_Z + 0.02
    assert final > log_Z - 0.05


def test_cnf_linear_field_matches_exact_pushforward(impl):
    m = impl("m6_flows")
    A = torch.tensor([[-0.5, 1.0], [-1.0, 0.2]])
    v = lambda z, t: z @ A.T
    z0 = torch.randn(50, 2)
    z1, dlogp = m.integrate_cnf(v, z0, 0.0, 1.0, steps=50)
    assert torch.allclose(z1, z0 @ torch.linalg.matrix_exp(A).T, atol=1e-4)
    assert torch.allclose(dlogp, torch.full((50,), -torch.trace(A).item()), atol=1e-4)


def test_targets_are_finite(impl):
    m = impl("m6_flows")
    z = torch.randn(100, 2) * 3
    assert torch.isfinite(m.energy_ring(z)).all() and torch.isfinite(m.energy_banana(z)).all()
