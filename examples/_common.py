"""Shared helpers for the example scripts."""
from __future__ import annotations

import argparse
import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import torch  # noqa: E402

OUT = pathlib.Path(__file__).resolve().parent.parent / "outputs"


def parser(description: str) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--smoke", action="store_true", help="tiny synthetic run to check the script works")
    p.add_argument("--seed", type=int, default=0)
    return p


def save(fig, name: str):
    OUT.mkdir(exist_ok=True)
    path = OUT / name
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    print(f"saved {path}")


def load_images(name="mnist", train=True, binarize=True, flat=True, smoke=False, n_smoke=512):
    """MNIST / Fashion-MNIST as a float tensor in [0, 1]. Requires torchvision (uv sync --extra examples).

    With smoke=True returns random binary images so scripts can be exercised offline.
    """
    if smoke:
        x = (torch.rand(n_smoke, 1, 28, 28) < 0.2).float()
        y = torch.randint(10, (n_smoke,))
    else:
        try:
            from torchvision import datasets
        except ImportError as e:  # pragma: no cover
            raise SystemExit("This example needs torchvision: uv sync --extra examples") from e
        cls = {"mnist": datasets.MNIST, "fashion": datasets.FashionMNIST}[name]
        ds = cls(OUT.parent / "data", train=train, download=True)
        x = ds.data.float().div(255).unsqueeze(1)
        y = ds.targets.clone()
        if binarize:
            x = torch.bernoulli(x, generator=torch.Generator().manual_seed(0))
    return (x.flatten(1) if flat else x), y


def image_grid(images, nrow=8):
    """images: (n, 1, 28, 28) or (n, 784) -> 2-D numpy array for imshow."""
    images = images.reshape(-1, 28, 28)[: nrow * nrow].cpu()
    n = images.shape[0]
    rows = (n + nrow - 1) // nrow
    canvas = torch.ones(rows * 30, nrow * 30)
    for i, im in enumerate(images):
        r, c = divmod(i, nrow)
        canvas[r * 30 + 1:r * 30 + 29, c * 30 + 1:c * 30 + 29] = im
    return canvas.numpy()
