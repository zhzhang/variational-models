"""Module 4: a VAE on binarised MNIST. Plots latents (z_dim=2), a decoded manifold, and the ELBO gap."""
import torch

from _common import image_grid, load_images, parser, plt, save
from varcourse.solutions import m4_vae as m

p = parser(__doc__)
p.add_argument("--z-dim", type=int, default=2)
p.add_argument("--epochs", type=int, default=10)
args = p.parse_args()
torch.manual_seed(args.seed)

x_train, _ = load_images("mnist", train=True, smoke=args.smoke)
x_test, y_test = load_images("mnist", train=False, smoke=args.smoke)
model = m.VAE(784, args.z_dim, hidden=64 if args.smoke else 400)
m.train_vae(model, x_train, epochs=1 if args.smoke else args.epochs, log_every=1)

with torch.no_grad():
    xb = x_test[:1000]
    parts = [model.elbo(xb) for _ in range(5)]
    elbo = torch.stack([p_[0] for p_ in parts]).mean().item()
    rec = torch.stack([p_[1] for p_ in parts]).mean().item()
    kl = torch.stack([p_[2] for p_ in parts]).mean().item()
log_px = m.importance_sampled_log_px(model, x_test[:200], K=50 if args.smoke else 500).mean().item()
print(f"test ELBO {elbo:.2f} = rec {rec:.2f} - KL {kl:.2f} nats; IS log p(x) ~ {log_px:.2f}")
print(f"active units: {m.active_units(model, x_test[:2000])}/{args.z_dim}")

fig, ax = plt.subplots(1, 3, figsize=(15, 5))
with torch.no_grad():
    mu, _ = model.encode(x_test[:5000])
if args.z_dim == 2:
    sc = ax[0].scatter(*mu.T, c=y_test[:5000], cmap="tab10", s=2); fig.colorbar(sc, ax=ax[0])
    g = torch.linspace(-3, 3, 20)
    zz = torch.stack(torch.meshgrid(g, -g, indexing="xy"), -1).reshape(-1, 2)
    with torch.no_grad():
        imgs = torch.sigmoid(model.decode(zz))
    ax[1].imshow(image_grid(imgs, 20), cmap="gray"); ax[1].set_title("decoded grid over [-3, 3]^2")
else:
    ax[0].hist(mu.var(0).numpy(), bins=20); ax[0].set_title("per-dim Var[E q(z|x)]")
    ax[1].imshow(image_grid(model.sample(64)), cmap="gray"); ax[1].set_title("samples")
with torch.no_grad():
    za, zb = model.encode(x_test[:1])[0], model.encode(x_test[1:2])[0]
    path = torch.cat([za + a * (zb - za) for a in torch.linspace(0, 1, 8)])
    ax[2].imshow(image_grid(torch.sigmoid(model.decode(path)), 8)[:30], cmap="gray"); ax[2].set_title("interpolation")
for a in ax[1:]:
    a.axis("off")
save(fig, f"m4_vae_z{args.z_dim}.png")
