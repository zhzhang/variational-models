"""Module 0: Monte Carlo KL error vs sample size, and forward vs reverse KL fits."""
import numpy as np

from _common import parser, plt, save
from varcourse.solutions import m0_kl as m

args = parser(__doc__).parse_args()
rng = np.random.default_rng(args.seed)

exact = m.gaussian_kl(0.0, 1.0, 1.0, 2.0)
ns = np.logspace(1, 3 if args.smoke else 4, 10).astype(int)
ses = []
for n in ns:
    _, se = m.mc_kl(lambda k, r: r.normal(0, 1, k), lambda z: m.gaussian_logpdf(z, 0, 1),
                    lambda z: m.gaussian_logpdf(z, 1, 2), n, rng)
    ses.append(se)

grid = np.linspace(-8, 8, 2001)
target = lambda x: m.mixture_logpdf(x, [0.5, 0.5], [-2.5, 2.5], [0.6, 0.6])
fits = {d: m.fit_gaussian_kl(target, grid, d, init=(0.5, 1.0)) for d in ("reverse", "forward")}

fig, ax = plt.subplots(1, 2, figsize=(10, 4))
ax[0].loglog(ns, ses, "o-", label="MC standard error")
ax[0].loglog(ns, ses[0] * np.sqrt(ns[0] / ns), "--", label=r"$\propto 1/\sqrt{n}$")
ax[0].set(xlabel="samples n", ylabel="SE", title=f"MC KL (exact = {exact:.3f})"); ax[0].legend()
ax[1].plot(grid, np.exp(target(grid)), "k", label="target p")
for d, (mu, s) in fits.items():
    ax[1].plot(grid, np.exp(m.gaussian_logpdf(grid, mu, s ** 2)), label=f"{d} KL: mu={mu:.2f}, sigma={s:.2f}")
ax[1].set(title="Reverse KL seeks a mode; forward KL covers mass"); ax[1].legend(fontsize=8)
save(fig, "m0_kl.png")
