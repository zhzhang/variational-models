import numpy as np
import pytest
import torch


def square(z):
    return (z ** 2).sum(-1)


MU, LOG_SIGMA = torch.tensor([0.7]), torch.tensor([np.log(1.5)], dtype=torch.float32)
# E[z^2] = mu^2 + sigma^2 -> d/dmu = 2 mu, d/dlog_sigma = 2 sigma^2
EXACT = torch.tensor([2 * 0.7, 2 * 1.5 ** 2])


def _check_unbiased(grads):
    mean, se = grads.mean(0), grads.std(0) / np.sqrt(len(grads))
    assert torch.all((mean - EXACT).abs() < 5 * se + 1e-3), (mean, EXACT, se)


def test_score_function_estimator_is_unbiased(impl):
    m = impl("m3_gradients")
    _check_unbiased(m.score_function_grads(square, MU, LOG_SIGMA, 200_000))


def test_reparam_estimator_is_unbiased(impl):
    m = impl("m3_gradients")
    _check_unbiased(m.reparam_grads(square, MU, LOG_SIGMA, 4000))


def test_reparam_has_lower_variance_than_score_function(impl):
    m = impl("m3_gradients")
    v_score = m.score_function_grads(square, MU, LOG_SIGMA, 20_000).var(0)
    v_rep = m.reparam_grads(square, MU, LOG_SIGMA, 2000).var(0)
    assert torch.all(v_rep < v_score / 3)


def test_baseline_reduces_variance_without_bias(impl):
    m = impl("m3_gradients")
    plain = m.score_function_grads(square, MU, LOG_SIGMA, 100_000)
    with_b = m.score_function_grads(square, MU, LOG_SIGMA, 100_000, baseline=0.7 ** 2 + 1.5 ** 2)
    _check_unbiased(with_b)
    assert torch.all(with_b.var(0) < plain.var(0))


def test_optimal_control_variate_beats_mean_baseline(impl):
    m = impl("m3_gradients")
    eps = torch.randn(200_000, 1)
    z = MU + LOG_SIGMA.exp() * eps
    f = square(z)
    s = torch.cat([eps / LOG_SIGMA.exp(), eps ** 2 - 1], 1)
    c = m.optimal_control_variate(f, s)
    var_opt = ((f[:, None] - c) * s).var(0)
    var_mean = ((f[:, None] - f.mean()) * s).var(0)
    assert torch.all(var_opt <= var_mean * 1.001)


@pytest.mark.slow
def test_bbvi_reparam_beats_reinforce(impl):
    m = impl("m3_gradients")
    X, y, w_true = m.make_logreg_data()
    mu_r, _, h_r = m.bbvi_logreg(X, y, "reparam", n_iter=300)
    _, _, h_s = m.bbvi_logreg(X, y, "score", n_iter=300)
    assert np.mean(h_r[-50:]) > np.mean(h_s[-50:])
    assert torch.corrcoef(torch.stack([mu_r, w_true]))[0, 1] > 0.8


def test_gumbel_softmax_frequencies_match_softmax(impl):
    m = impl("m3_gradients")
    logits = torch.tensor([1.0, 0.0, -1.0]).repeat(50_000, 1)
    y = m.gumbel_softmax(logits, tau=0.5, hard=True)
    assert torch.allclose(y.sum(-1), torch.ones(50_000))
    freq = y.mean(0)
    assert torch.allclose(freq, torch.softmax(logits[0], 0), atol=0.01)


def test_gumbel_softmax_straight_through_has_gradient(impl):
    m = impl("m3_gradients")
    logits = torch.zeros(4, 3, requires_grad=True)
    y = m.gumbel_softmax(logits, tau=1.0, hard=True)
    (y * torch.arange(3.0)).sum().backward()
    assert logits.grad is not None and logits.grad.abs().sum() > 0
