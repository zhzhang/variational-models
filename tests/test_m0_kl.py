import numpy as np
import pytest


def test_gaussian_kl_known_value(impl):
    m = impl("m0_kl")
    # KL(N(0,1) || N(1,2)) = 0.5*(log 2 + (1+1)/2 - 1) = 0.5*log 2
    assert m.gaussian_kl(0.0, 1.0, 1.0, 2.0) == pytest.approx(0.5 * np.log(2))


def test_gaussian_kl_is_zero_iff_equal_and_nonnegative(impl, rng):
    m = impl("m0_kl")
    mu, var = rng.normal(size=5), rng.uniform(0.1, 3, size=5)
    assert m.gaussian_kl(mu, var, mu, var) == pytest.approx(0.0, abs=1e-12)
    for _ in range(50):
        a = m.gaussian_kl(rng.normal(size=3), rng.uniform(0.1, 3, 3), rng.normal(size=3), rng.uniform(0.1, 3, 3))
        assert a >= 0


def test_mvn_kl_matches_diagonal_formula(impl, rng):
    m = impl("m0_kl")
    mu1, mu2 = rng.normal(size=4), rng.normal(size=4)
    v1, v2 = rng.uniform(0.2, 2, 4), rng.uniform(0.2, 2, 4)
    assert m.mvn_kl(mu1, np.diag(v1), mu2, np.diag(v2)) == pytest.approx(m.gaussian_kl(mu1, v1, mu2, v2))


def test_mvn_kl_full_covariance_against_monte_carlo(impl, rng):
    m = impl("m0_kl")
    A = rng.normal(size=(3, 3)); cov1 = A @ A.T + 0.5 * np.eye(3)
    B = rng.normal(size=(3, 3)); cov2 = B @ B.T + 0.5 * np.eye(3)
    mu1, mu2 = rng.normal(size=3), rng.normal(size=3)
    from scipy.stats import multivariate_normal as mvn
    z = rng.multivariate_normal(mu1, cov1, size=200_000)
    mc = np.mean(mvn(mu1, cov1).logpdf(z) - mvn(mu2, cov2).logpdf(z))
    assert m.mvn_kl(mu1, cov1, mu2, cov2) == pytest.approx(mc, rel=0.02)


def test_mc_kl_is_unbiased_and_se_shrinks(impl, rng):
    m = impl("m0_kl")
    exact = m.gaussian_kl(0.3, 0.5, -0.2, 1.7)
    sample = lambda n, r: r.normal(0.3, np.sqrt(0.5), size=n)
    lq = lambda z: m.gaussian_logpdf(z, 0.3, 0.5)
    lp = lambda z: m.gaussian_logpdf(z, -0.2, 1.7)
    est_small, se_small = m.mc_kl(sample, lq, lp, 100, rng)
    est_big, se_big = m.mc_kl(sample, lq, lp, 100_000, rng)
    assert abs(est_big - exact) < 5 * se_big
    assert se_big < se_small / 10  # SE ~ 1/sqrt(n): ratio should be ~31


def test_reverse_kl_is_mode_seeking_forward_is_mass_covering(impl):
    m = impl("m0_kl")
    target = lambda x: m.mixture_logpdf(x, [0.5, 0.5], [-3.0, 3.0], [0.5, 0.5])
    grid = np.linspace(-10, 10, 4001)
    mu_r, sig_r = m.fit_gaussian_kl(target, grid, "reverse", init=(1.0, 1.0))
    mu_f, sig_f = m.fit_gaussian_kl(target, grid, "forward", init=(1.0, 1.0))
    # Reverse KL locks onto one mode with roughly that mode's width.
    assert abs(abs(mu_r) - 3.0) < 0.1 and sig_r == pytest.approx(np.sqrt(0.5), rel=0.1)
    # Forward KL matches moments: mean 0, variance 0.5 + 9.
    assert abs(mu_f) < 0.05 and sig_f == pytest.approx(np.sqrt(9.5), rel=0.02)
