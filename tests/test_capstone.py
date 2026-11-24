import pytest
import torch


def test_autoencoder_shapes_and_loss(impl):
    m = impl("capstone")
    ae = m.ConvKLAutoencoder()
    x = torch.rand(4, 1, 28, 28)
    mu, logvar = ae.encode(x)
    assert mu.shape == (4, 4, 7, 7)
    assert ae.decode(mu).shape == x.shape
    loss, rec, kl = ae.loss(x)
    assert loss.ndim == 0 and rec > 0 and kl >= 0


def test_label_dropout_rate(impl):
    m = impl("capstone")
    y = torch.zeros(100_000, dtype=torch.long)
    dropped = m.drop_labels(y, n_classes=10, p_uncond=0.1, generator=torch.Generator().manual_seed(0))
    assert (dropped == 10).float().mean().item() == pytest.approx(0.1, abs=0.005)
    assert set(dropped.unique().tolist()) <= {0, 10}


def test_latent_scaling_gives_unit_std(impl):
    m = impl("capstone")
    ae = m.ConvKLAutoencoder()
    z, scale = m.encode_dataset(ae, torch.rand(64, 1, 28, 28))
    assert z.std().item() == pytest.approx(1.0, rel=1e-4)


@pytest.mark.slow
def test_one_training_step_and_guided_sampling(impl):
    m = impl("capstone")
    net = m.LatentVelocityNet(ch=32)
    z0, y = torch.randn(16, 4, 7, 7), torch.randint(10, (16,))
    opt = torch.optim.Adam(net.parameters(), 1e-3)
    loss = m.latent_fm_loss(net, z0, y)
    loss.backward(); opt.step()
    assert torch.isfinite(loss)
    out = m.guided_sample(net, torch.arange(4), w=3.0, shape=(4, 7, 7), steps=5)
    assert out.shape == (4, 4, 7, 7) and torch.isfinite(out).all()
