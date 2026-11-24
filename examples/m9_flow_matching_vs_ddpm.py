"""Module 9: flow matching vs DDPM vs DDIM on 2-D data at equal step counts; trajectory straightness."""
import torch

from _common import parser, plt, save
from varcourse.solutions import m7_ddpm as m7
from varcourse.solutions import m9_flow_matching as m9

args = parser(__doc__).parse_args()
torch.manual_seed(args.seed)
data, centers = m7.eight_gaussians(20_000)
train_steps = 300 if args.smoke else 4000

fm = m9.VelocityMLP(2, 256)
m9.train_flow_matching(fm, data, steps=train_steps, batch_size=512)
sched = m7.Schedule(T=1000)
dd = m7.MLPDenoiser(2, 256, T=1000)
m7.train_denoiser(sched, dd, data, steps=train_steps, batch_size=512)


def quality(x):
    return (torch.cdist(x, centers).min(1).values < 1.0).float().mean().item()


steps = [1, 4, 16, 64]
res = {"flow matching (Euler)": [], "DDIM": []}
for s in steps:
    res["flow matching (Euler)"].append(quality(m9.euler_sample(fm, (2000, 2), steps=s)))
    res["DDIM"].append(quality(m7.ddim_sample(sched, dd, (2000, 2), n_steps=s)))
anc = quality(m7.ancestral_sample(sched, dd, (2000, 2)))
print("quality by steps", res, "| DDPM ancestral (1000 steps):", anc)

_, traj = m9.euler_sample(fm, (300, 2), steps=50, return_trajectory=True)
print(f"straightness: flow matching {m9.trajectory_straightness(traj):.3f}")
fig, ax = plt.subplots(1, 2, figsize=(11, 5))
for k, v in res.items():
    ax[0].plot(steps, v, "o-", label=k)
ax[0].axhline(anc, ls="--", c="k", label="DDPM ancestral, 1000 steps")
ax[0].set(xscale="log", xlabel="sampling steps", ylabel="fraction near a mode"); ax[0].legend()
T = torch.stack(traj)
for i in range(300):
    ax[1].plot(T[:, i, 0], T[:, i, 1], lw=0.5, alpha=0.5)
ax[1].scatter(*T[-1].T, s=3, c="k"); ax[1].set(title="learned flow-matching trajectories", aspect="equal")
save(fig, "m9_flow_matching.png")
