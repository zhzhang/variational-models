"""Module 2: CAVI vs SVI on a Bayesian mixture, and mean-field on a correlated Gaussian."""
import time

import numpy as np

from _common import parser, plt, save
from varcourse.solutions import m2_cavi as m

args = parser(__doc__).parse_args()
rng = np.random.default_rng(args.seed)
N = 5_000 if args.smoke else 100_000
X, mu_true, _ = m.sample_data(N, 3, D=2, sigma2=25.0, rng=rng)

t0 = time.time(); vp_c, hist = m.cavi(X, 3, 25.0, n_iter=50, rng=rng); t_cavi = time.time() - t0
t0 = time.time(); vp_s = m.svi(X, 3, 25.0, n_steps=300, batch_size=128, rng=rng); t_svi = time.time() - t0
print(f"CAVI: ELBO {hist[-1]:.1f} in {t_cavi:.2f}s | SVI: ELBO {m.elbo(X, vp_s, 25.0):.1f} in {t_svi:.2f}s")

Sigma = np.array([[1.0, 0.9], [0.9, 1.0]]); mu = np.array([0.0, 0.0])
traj, var = m.mean_field_gaussian(mu, np.linalg.inv(Sigma), n_iter=8, m0=[-2.0, 1.5])

fig, ax = plt.subplots(1, 3, figsize=(15, 4.5))
ax[0].plot(hist); ax[0].set(title="CAVI ELBO (must be monotone)", xlabel="iteration")
ax[1].scatter(*X[:3000].T, s=2, alpha=0.3); ax[1].scatter(*vp_c.m.T, c="r", marker="x", s=80, label="CAVI")
ax[1].scatter(*vp_s.m.T, c="g", marker="+", s=80, label="SVI"); ax[1].legend(); ax[1].set_title("posterior means")
g = np.linspace(-3, 3, 200); G = np.stack(np.meshgrid(g, g), -1)
P = np.linalg.inv(Sigma); true_d = np.exp(-0.5 * np.einsum("...i,ij,...j", G, P, G))
q_d = np.exp(-0.5 * (G[..., 0] ** 2 / var[0] + G[..., 1] ** 2 / var[1]))
ax[2].contour(g, g, true_d, colors="k", levels=4); ax[2].contour(g, g, q_d, colors="C1", levels=4)
ax[2].plot(*traj.T, "o-", c="C3", ms=3); ax[2].set(title="mean field: zig-zag, too-narrow q", aspect="equal")
save(fig, "m2_cavi.png")
