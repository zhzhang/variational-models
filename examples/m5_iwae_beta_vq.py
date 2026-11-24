"""Module 5: IWAE with K = 1, 5, 50; a beta sweep on the rate-distortion plane; VQ-VAE codebook usage."""
import torch

from _common import load_images, parser, plt, save
from varcourse.solutions import m4_vae as m4
from varcourse.solutions import m5_better_vaes as m5

p = parser(__doc__)
p.add_argument("--epochs", type=int, default=5)
args = p.parse_args()
torch.manual_seed(args.seed)
x, _ = load_images("mnist", smoke=args.smoke)
x_test, _ = load_images("mnist", train=False, smoke=args.smoke)
epochs, hidden = (1, 64) if args.smoke else (args.epochs, 400)


def train(model, loss_fn):
    opt = torch.optim.Adam(model.parameters(), 1e-3)
    for _ in range(epochs):
        for i in range(0, len(x), 128):
            loss = loss_fn(model, x[i:i + 128])
            opt.zero_grad(); loss.backward(); opt.step()
    return model


results = {}
for K in (1, 5, 50):
    model = train(m4.VAE(784, 16, hidden), lambda mdl, xb: m5.iwae_loss(mdl, xb, K))
    ll = m4.importance_sampled_log_px(model, x_test[:200], K=100 if args.smoke else 2000).mean().item()
    results[K] = (ll, m4.active_units(model, x_test[:2000]))
    print(f"IWAE K={K}: log p(x) ~ {ll:.2f}, active units {results[K][1]}")

rd = []
for beta in (0.25, 1.0, 4.0):
    def loss_fn(mdl, xb, beta=beta):
        _, rec, kl = mdl.elbo(xb)
        return m5.beta_vae_loss(rec, kl, beta)
    model = train(m4.VAE(784, 16, hidden), loss_fn)
    with torch.no_grad():
        _, rec, kl = model.elbo(x_test[:1000])
    rd.append((beta, kl.mean().item(), -rec.mean().item()))

vq = m5.VQVAE(hidden=hidden)
opt = torch.optim.Adam(vq.parameters(), 1e-3)
for _ in range(epochs):
    for i in range(0, len(x), 128):
        loss, _, _ = vq(x[i:i + 128]); opt.zero_grad(); loss.backward(); opt.step()
with torch.no_grad():
    _, _, idx = vq(x_test[:2000])
usage = torch.bincount(idx.flatten(), minlength=64)

fig, ax = plt.subplots(1, 3, figsize=(15, 4))
ax[0].bar([str(k) for k in results], [r[0] for r in results.values()]); ax[0].set(title="log p(x) by K", xlabel="K")
ax[0].set_ylim(min(r[0] for r in results.values()) - 2, max(r[0] for r in results.values()) + 1)
ax[1].plot([r[1] for r in rd], [r[2] for r in rd], "o-")
for b, R, D in rd:
    ax[1].annotate(f"beta={b}", (R, D))
ax[1].set(xlabel="rate (KL, nats)", ylabel="distortion (-rec, nats)", title="beta-VAE rate-distortion")
ax[2].bar(range(64), usage.numpy()); ax[2].set(title=f"VQ codebook usage ({int((usage > 0).sum())}/64 used)")
save(fig, "m5_better_vaes.png")
