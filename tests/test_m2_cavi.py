import numpy as np
import pytest


@pytest.fixture
def data(impl):
    m = impl("m2_cavi")
    X, mu, c = m.sample_data(800, 3, D=2, sigma2=25.0, rng=np.random.default_rng(3))
    return X, mu


def test_phi_rows_sum_to_one(impl, data, rng):
    m = impl("m2_cavi")
    X, _ = data
    vp = m.init_variational(X, 3, rng)
    phi = m.update_phi(X, vp.m, vp.s2)
    assert np.allclose(phi.sum(1), 1.0)


def test_cavi_elbo_is_monotone(impl, data, rng):
    m = impl("m2_cavi")
    X, _ = data
    _, hist = m.cavi(X, 3, sigma2=25.0, n_iter=100, rng=rng)
    assert len(hist) > 2
    assert np.all(np.diff(hist) >= -1e-7), "an ELBO decrease means a bug in an update or in the ELBO"


def test_each_coordinate_update_is_optimal(impl, data, rng):
    """Perturbing a freshly-updated factor can only lower the ELBO."""
    m = impl("m2_cavi")
    X, _ = data
    vp = m.init_variational(X, 3, rng)
    vp.m, vp.s2 = m.update_mu(X, vp.phi, 25.0)
    best = m.elbo(X, vp, 25.0)
    for _ in range(10):
        pert = m.VariationalParams(vp.m + 0.05 * rng.normal(size=vp.m.shape), vp.s2 * np.exp(0.1 * rng.normal(size=3)), vp.phi)
        assert m.elbo(X, pert, 25.0) <= best + 1e-9


def test_cavi_recovers_cluster_means(impl, data):
    m = impl("m2_cavi")
    X, mu = data
    best = max((m.cavi(X, 3, 25.0, 200, np.random.default_rng(s)) for s in range(6)), key=lambda r: r[1][-1])[0]
    for k in range(3):
        assert np.min(np.linalg.norm(best.m - mu[k], axis=1)) < 0.2


def test_svi_reaches_cavi_quality(impl, rng):
    m = impl("m2_cavi")
    X, mu, _ = m.sample_data(20_000, 3, D=2, sigma2=25.0, rng=np.random.default_rng(7))
    cavi_best = max(m.cavi(X, 3, 25.0, 100, np.random.default_rng(s))[1][-1] for s in range(3))
    svi_best = max(m.elbo(X, m.svi(X, 3, 25.0, n_steps=300, batch_size=100, rng=np.random.default_rng(s)), 25.0)
                   for s in range(3))
    assert svi_best > cavi_best - 0.002 * abs(cavi_best)


def test_normal_gamma_cavi_close_to_exact(impl, rng):
    m = impl("m2_cavi")
    x = rng.normal(1.5, 0.7, size=2000)
    vi = m.normal_gamma_cavi(x)
    ex = m.normal_gamma_exact(x)
    assert vi["mu_N"] == pytest.approx(ex["mu"], rel=1e-12)
    assert vi["a_N"] / vi["b_N"] == pytest.approx(ex["a"] / ex["b"], rel=0.01)
    assert vi["a_N"] / vi["b_N"] == pytest.approx(1 / 0.7 ** 2, rel=0.1)


def test_mean_field_gaussian_underestimates_variance(impl):
    m = impl("m2_cavi")
    Sigma = np.array([[1.0, 0.9], [0.9, 1.0]])
    Lam = np.linalg.inv(Sigma)
    mu = np.array([1.0, -1.0])
    traj, var = m.mean_field_gaussian(mu, Lam, n_iter=200)
    assert np.allclose(traj[-1], mu, atol=1e-6)
    assert np.all(var < np.diag(Sigma))
    assert var == pytest.approx(1 - 0.9 ** 2)
