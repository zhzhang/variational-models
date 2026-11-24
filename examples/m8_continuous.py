"""Module 8: SDE vs probability-flow ODE sampling, NFE trade-off, and exact likelihood via the ODE."""
import math

import torch

from _common import parser, plt, save
from varcourse.solutions import m8_continuous as m

args = parser(__doc__).parse_args()
torch.manual_seed(args.seed)
ang = torch.arange(8) * (2 * math.pi / 8)
gmm = dict(weights=torch.full((8,), 1 / 8), means=4 * torch.stack([ang.cos(), ang.sin()], 1), var=0.09)
score = lambda x, t: m.vp_gmm_score(x, t, **gmm)

n = 1000 if args.smoke else 4000
budgets = [5, 10, 25, 100] if args.smoke else [5, 10, 25, 50, 100, 400]


def quality(x):
    return (torch.cdist(x, gmm["means"]).min(1).values < 0.6).float().mean().item()


q_sde = [quality(m.reverse_sde_sample(score, (n, 2), steps=s)) for s in budgets]
q_ode = [quality(m.pf_ode_sample(score, (n, 2), steps=max(1, s // 2))) for s in budgets]  # Heun = 2 NFE/step

x_test = gmm["means"][torch.randint(8, (200,))] + 0.3 * torch.randn(200, 2)
ll_ode = m.pf_ode_log_likelihood(score, x_test, steps=50 if args.smoke else 200).mean().item()
comp = -0.5 * ((x_test[:, None] - gmm["means"][None]) ** 2).sum(-1) / 0.09 - math.log(2 * math.pi * 0.09)
ll_true = (torch.logsumexp(comp, 1) - math.log(8)).mean().item()
print(f"PF-ODE log-likelihood {ll_ode:.3f} vs exact {ll_true:.3f}")

fig, ax = plt.subplots(1, 3, figsize=(15, 4.5))
ax[0].plot(budgets, q_sde, "o-", label="reverse SDE (Euler-Maruyama)")
ax[0].plot(budgets, q_ode, "s-", label="PF-ODE (Heun)")
ax[0].set(xscale="log", xlabel="network evaluations", ylabel="fraction near a mode", title="Quality vs NFE"); ax[0].legend()
for a, (name, fn) in zip(ax[1:], [("SDE, 100 steps", m.reverse_sde_sample), ("ODE, 50 Heun steps", m.pf_ode_sample)]):
    x = fn(score, (n, 2), steps=100 if "SDE" in name else 50, generator=torch.Generator().manual_seed(0))
    a.scatter(*x.T, s=1, alpha=0.4); a.set(title=name, aspect="equal")
save(fig, "m8_continuous.png")
