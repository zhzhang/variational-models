"""Module 3: gradient-estimator variance study and BBVI on Bayesian logistic regression."""
import numpy as np
import torch

from _common import parser, plt, save
from varcourse.solutions import m3_gradients as m

args = parser(__doc__).parse_args()
torch.manual_seed(args.seed)
X, y, w = m.make_logreg_data(N=300, d=20)
mu, ls = torch.zeros(20), torch.full((20,), -1.0)
f = lambda z: m.logreg_log_joint(z, X, y)

ns = [1, 4, 16, 64] if args.smoke else [1, 4, 16, 64, 256]
reps = 20 if args.smoke else 100
logvar = {"score": [], "score+baseline": [], "reparam": []}
base = float(f(mu + ls.exp() * torch.randn(1000, 20)).mean())
for n in ns:
    for name in logvar:
        ests = []
        for _ in range(reps):
            if name == "reparam":
                g = m.reparam_grads(f, mu, ls, n)
            else:
                g = m.score_function_grads(f, mu, ls, n, baseline=base if "baseline" in name else 0.0)
            ests.append(g.mean(0))
        logvar[name].append(np.log10(torch.stack(ests).var(0).mean().item()))

iters = 100 if args.smoke else 500
curves = {meth: m.bbvi_logreg(X, y, meth, n_iter=iters)[2] for meth in ("score", "score_baseline", "reparam")}

fig, ax = plt.subplots(1, 2, figsize=(11, 4))
for k, v in logvar.items():
    ax[0].plot(ns, v, "o-", label=k)
ax[0].set(xscale="log", xlabel="MC samples", ylabel="log10 gradient variance", title="Estimator variance"); ax[0].legend()
for k, v in curves.items():
    ax[1].plot(v, label=k, alpha=0.8)
ax[1].set(xlabel="iteration", ylabel="ELBO", title="BBVI on logistic regression", ylim=(min(curves["reparam"]) - 50, None))
ax[1].legend()
save(fig, "m3_gradients.png")
