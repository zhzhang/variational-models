"""Capstone: a KL autoencoder on Fashion-MNIST, then class-conditional flow matching on its latents,
then classifier-free guided samples at w in {0, 1, 3, 7}."""
import torch

from _common import image_grid, load_images, parser, plt, save
from varcourse.solutions import capstone as m

p = parser(__doc__)
p.add_argument("--ae-epochs", type=int, default=5)
p.add_argument("--fm-epochs", type=int, default=20)
args = p.parse_args()
torch.manual_seed(args.seed)

x, y = load_images("fashion", binarize=False, flat=False, smoke=args.smoke)
ae_epochs, fm_epochs = (1, 1) if args.smoke else (args.ae_epochs, args.fm_epochs)

ae = m.ConvKLAutoencoder()
opt = torch.optim.Adam(ae.parameters(), 1e-3)
for ep in range(ae_epochs):
    perm = torch.randperm(len(x))
    for i in range(0, len(x), 128):
        loss, rec, kl = ae.loss(x[perm[i:i + 128]])
        opt.zero_grad(); loss.backward(); opt.step()
    print(f"AE epoch {ep}: rec {rec.item():.1f} KL {kl.item():.1f}")
ae.eval()

z, scale = m.encode_dataset(ae, x)
net = m.LatentVelocityNet(ch=32 if args.smoke else 64)
opt = torch.optim.Adam(net.parameters(), 2e-4)
for ep in range(fm_epochs):
    perm = torch.randperm(len(z))
    for i in range(0, len(z), 256):
        loss = m.latent_fm_loss(net, z[perm[i:i + 256]], y[perm[i:i + 256]])
        opt.zero_grad(); loss.backward(); opt.step()
    print(f"FM epoch {ep}: loss {loss.item():.4f}")

labels = torch.arange(10).repeat_interleave(1 if args.smoke else 8)
fig, ax = plt.subplots(1, 4, figsize=(20, 5))
for a, w in zip(ax, (0.0, 1.0, 3.0, 7.0)):
    zs = m.guided_sample(net, labels, w, shape=(4, 7, 7), steps=10 if args.smoke else 50)
    with torch.no_grad():
        imgs = torch.sigmoid(ae.decode(zs / scale))
    a.imshow(image_grid(imgs, 8 if not args.smoke else 4), cmap="gray"); a.set_title(f"guidance w = {w}"); a.axis("off")
save(fig, "capstone_cfg.png")
