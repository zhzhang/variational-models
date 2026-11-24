import numpy as np
import pytest


@pytest.fixture
def blobs(rng, impl):
    m = impl("m1_em")
    true = m.GMMParams(
        weights=np.array([0.3, 0.5, 0.2]),
        means=np.array([[-4.0, 0.0], [0.0, 4.0], [4.0, -1.0]]),
        covs=np.array([np.eye(2) * 0.5, [[1.0, 0.6], [0.6, 1.0]], np.eye(2) * 0.3]),
    )
    X, z = m.sample_gmm(1500, true, rng)
    return X, true


def test_responsibilities_are_a_distribution(impl, blobs, rng):
    m = impl("m1_em")
    X, _ = blobs
    resp, ll = m.e_step(X, m.init_params(X, 3, rng))
    assert resp.shape == (len(X), 3)
    assert np.allclose(resp.sum(1), 1.0) and (resp >= 0).all()
    assert np.isfinite(ll)


def test_elbo_equals_loglik_right_after_e_step(impl, blobs, rng):
    """The E-step closes the gap: KL(q || p(z|x)) = 0."""
    m = impl("m1_em")
    X, _ = blobs
    params = m.init_params(X, 3, rng)
    resp, ll = m.e_step(X, params)
    assert m.elbo(X, params, resp) == pytest.approx(ll, rel=1e-10)
    assert ll == pytest.approx(m.log_likelihood(X, params), rel=1e-10)


def test_elbo_is_a_lower_bound_for_any_q(impl, blobs, rng):
    m = impl("m1_em")
    X, _ = blobs
    params = m.init_params(X, 3, rng)
    q = rng.dirichlet(np.ones(3), size=len(X))
    assert m.elbo(X, params, q) < m.log_likelihood(X, params)


def test_em_log_likelihood_is_monotone(impl, blobs, rng):
    m = impl("m1_em")
    X, _ = blobs
    _, hist = m.fit_em(X, 3, n_iter=60, rng=rng)
    ll = np.array([h["loglik"] for h in hist])
    assert np.all(np.diff(ll) >= -1e-8)
    # M-step raises the bound above the pre-M log-likelihood.
    for h in hist:
        assert h["elbo_after_m"] >= h["loglik"] - 1e-8


def test_em_recovers_true_means(impl, blobs, rng):
    m = impl("m1_em")
    X, true = blobs
    best = max((m.fit_em(X, 3, n_iter=200, rng=np.random.default_rng(s)) for s in range(5)),
               key=lambda r: r[1][-1]["loglik"])[0]
    for mu in true.means:
        assert np.min(np.linalg.norm(best.means - mu, axis=1)) < 0.25


def test_mean_field_ising_fixed_point_and_phase_transition(impl):
    m = impl("m1_em")
    Jm = m.ising_grid_couplings(10)
    # Mean-field critical temperature for a 2-D grid is beta_c = 1/4 (z = 4 neighbours).
    hot = m.mean_field_ising(Jm, 0.0, beta=0.15, n_iter=2000)
    cold = m.mean_field_ising(Jm, 0.0, beta=0.5, n_iter=2000)
    assert np.abs(hot).mean() < 1e-3
    assert np.abs(cold).mean() > 0.9
    # Self-consistency holds at convergence.
    assert np.allclose(cold, np.tanh(0.5 * (Jm @ cold)), atol=1e-6)


def test_mean_field_updates_lower_free_energy(impl):
    m = impl("m1_em")
    Jm = m.ising_grid_couplings(6)
    rng = np.random.default_rng(1)
    m0 = rng.uniform(-0.2, 0.2, 36)
    f0 = m.mean_field_free_energy(Jm, 0.1, 0.4, m0)
    m1 = m.mean_field_ising(Jm, 0.1, 0.4, n_iter=300, m0=m0)
    assert m.mean_field_free_energy(Jm, 0.1, 0.4, m1) < f0
