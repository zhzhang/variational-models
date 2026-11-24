"""Module 7: DDPM on 2-D data (always) and on MNIST (--mnist). Compares ancestral vs DDIM sampling
and reports the full variational bound in bits/dim."""
import math
import time

import torch

from _common import OUT, image_grid, load_images, parser, plt, save
from varcourse.solutions import m7_ddpm as m

p = parser(__doc__)
p.add_argument("--mnist", action="store_true")
p.add_argument("--epochs", type=int, default=15)
args = p.parse_args()
torch.manual_seed(args.seed)

# ---- 2-D ----
sched = m.Schedule(T=100)
data, _ = m.eight_gaussians(20_000)
model = m.MLPDenoiser(2, 256, T=100)
m.train_denoiser(sched, model, data, steps=200 if args.smoke else 4000, batch_size=512, lr=1e-3)
_, traj = m.ancestral_sample(sched, lambda x, t: model(x, t), (3000, 2), return_trajectory=True)
fig, ax = plt.subplots(1, 5, figsize=(20, 4))
for a, t in zip(ax, (100, 75, 50, 25, 0)):
    x = traj[100 - t]
    a.scatter(*x.T, s=1, alpha=0.4); a.set(title=f"t = {t}", xlim=(-6, 6), ylim=(-6, 6), aspect="equal")
save(fig, "m7_ddpm_2d.png")

if not (args.mnist or args.smoke):
    raise SystemExit(0)

# ---- MNIST ----
sched = m.Schedule(T=1000)
x, _ = load_images("mnist", binarize=False, flat=False, smoke=args.smoke)
x = x * 2 - 1  # scale to [-1, 1]
net = m.TinyUNet(ch=32 if args.smoke else 64)
opt = torch.optim.Adam(net.parameters(), 2e-4)
for epoch in range(1 if args.smoke else args.epochs):
    perm = torch.randperm(len(x))
    for i in range(0, len(x), 128):
        loss = m.loss_simple(sched, net, x[perm[i:i + 128]])
        opt.zero_grad(); loss.backward(); opt.step()
    print(f"epoch {epoch}: loss {loss.item():.4f}")

net.eval()
n = 4 if args.smoke else 64
t0 = time.time(); anc = m.ancestral_sample(sched, net, (n, 1, 28, 28)); t_anc = time.time() - t0
t0 = time.time(); ddim = m.ddim_sample(sched, net, (n, 1, 28, 28), n_steps=50); t_ddim = time.time() - t0
print(f"ancestral 1000 steps: {t_anc:.1f}s, DDIM 50 steps: {t_ddim:.1f}s")

# Full VLB in bits/dim on a few test images (continuous Gaussian decoder; for discrete
# data the proper L_0 uses a discretised Gaussian - see Ho et al. section 3.3).
x_test, _ = load_images("mnist", train=False, binarize=False, flat=False, smoke=args.smoke)
xt = x_test[: 8 if args.smoke else 64] * 2 - 1
nelbo = m.vlb_terms(sched, net, xt).sum(1).mean().item()
print(f"VLB: {nelbo / (784 * math.log(2)):.3f} bits/dim (continuous density on [-1,1], not comparable to discrete NLL)")

fig, ax = plt.subplots(1, 2, figsize=(10, 5))
ax[0].imshow(image_grid((anc + 1) / 2), cmap="gray"); ax[0].set_title("ancestral, 1000 steps")
ax[1].imshow(image_grid((ddim + 1) / 2), cmap="gray"); ax[1].set_title("DDIM, 50 steps")
for a in ax:
    a.axis("off")
save(fig, "m7_ddpm_mnist.png")
torch.save(net.state_dict(), OUT / "m7_unet.pt")
