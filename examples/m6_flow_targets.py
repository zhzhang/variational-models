"""Module 6: fit planar flows (K = 2, 8, 32) and a RealNVP to the ring and banana energies."""
import torch

from _common import parser, plt, save
from varcourse.solutions import m6_flows as m

args = parser(__doc__).parse_args()
torch.manual_seed(args.seed)
steps = 200 if args.smoke else 3000
targets = {"ring": m.energy_ring, "banana": m.energy_banana}
flows = {"planar K=2": lambda: m.planar(2, 2), "planar K=8": lambda: m.planar(2, 8),
         "planar K=32": lambda: m.planar(2, 32), "RealNVP x4": lambda: m.realnvp(2, 4)}

g = torch.linspace(-4, 4, 200)
G = torch.stack(torch.meshgrid(g, g, indexing="xy"), -1).reshape(-1, 2)
fig, ax = plt.subplots(len(targets), len(flows) + 1, figsize=(4 * (len(flows) + 1), 4 * len(targets)))
for r, (tname, target) in enumerate(targets.items()):
    ax[r, 0].imshow(target(G).exp().reshape(200, 200), origin="lower", extent=(-4, 4, -4, 4)); ax[r, 0].set_title(tname)
    for c, (fname, make) in enumerate(flows.items(), start=1):
        flow = make()
        hist = m.fit_flow(flow, target, steps=steps, lr=5e-3 if "Real" in fname else 1e-2)
        with torch.no_grad():
            zk, _ = flow(torch.randn(5000, 2))
        ax[r, c].hist2d(zk[:, 0].numpy(), zk[:, 1].numpy(), bins=100, range=[[-4, 4], [-4, 4]])
        ax[r, c].set_title(f"{fname}: ELBO {sum(hist[-50:]) / 50:.2f}")
save(fig, "m6_flows.png")
