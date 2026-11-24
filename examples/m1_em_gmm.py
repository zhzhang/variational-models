"""Module 1: EM on a 2-D Gaussian mixture, plus mean-field magnetisation of an Ising grid."""
import numpy as np
from matplotlib.patches import Ellipse

from _common import parser, plt, save
from varcourse.solutions import m1_em as m

args = parser(__doc__).parse_args()
rng = np.random.default_rng(args.seed)
true = m.GMMParams(np.array([0.3, 0.4, 0.3]), np.array([[-3.0, 0], [0, 3], [3, -1]]),
                   np.array([np.eye(2) * 0.6, [[1, 0.7], [0.7, 1]], np.eye(2) * 0.4]))
X, _ = m.sample_gmm(300 if args.smoke else 1500, true, rng)

params = m.init_params(X, 3, rng)
snapshots, lls = {}, []
for it in range(60):
    if it in (0, 5, 20):
        snapshots[it] = params
    resp, ll = m.e_step(X, params)
    lls.append(ll)
    params = m.m_step(X, resp)
snapshots[59] = params


def draw(ax, p, title):
    ax.scatter(*X.T, s=3, alpha=0.3)
    for mu, cov in zip(p.means, p.covs):
        vals, vecs = np.linalg.eigh(cov)
        ang = np.degrees(np.arctan2(vecs[1, 1], vecs[0, 1]))
        ax.add_patch(Ellipse(mu, *(4 * np.sqrt(vals[::-1])), angle=ang, fill=False, lw=2, color="C3"))
    ax.set_title(title); ax.set_aspect("equal")


fig, axes = plt.subplots(1, 5, figsize=(20, 4))
for ax, (it, p) in zip(axes, snapshots.items()):
    draw(ax, p, f"iteration {it}")
axes[-1].plot(lls); axes[-1].set(title="log-likelihood (monotone)", xlabel="iteration")
save(fig, "m1_em.png")

Jm = m.ising_grid_couplings(12 if args.smoke else 20)
temps = np.linspace(1.0, 7.0, 30)
mags = [np.abs(m.mean_field_ising(Jm, 0.0, 1 / T, n_iter=400)).mean() for T in temps]
fig, ax = plt.subplots(figsize=(5, 4))
ax.plot(temps, mags, "o-"); ax.axvline(4.0, ls="--", c="k", label="mean-field $T_c = 4$")
ax.set(xlabel="temperature T", ylabel="|m|", title="Mean-field Ising"); ax.legend()
save(fig, "m1_ising.png")
