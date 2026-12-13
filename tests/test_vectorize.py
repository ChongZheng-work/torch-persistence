import numpy as np
import pytest
import torch

from torch_persistence import (
    BettiCurve,
    PersistenceImage,
    PersistenceLandscape,
    PersLay,
    pad_diagrams,
    sliced_wasserstein,
    topk_persistence_loss,
    total_persistence,
)
from torch_persistence.models import PersistenceImageClassifier, PersLayClassifier, PointNet


def random_diagram(n, seed):
    g = torch.Generator().manual_seed(seed)
    b = torch.rand(n, generator=g, dtype=torch.float64) * 0.5
    return torch.stack([b, b + torch.rand(n, generator=g, dtype=torch.float64) * 0.5], 1)


LAYERS = [
    lambda: PersistenceImage(8, (0, 1), (0, 1), 0.1, learn_bandwidth=True),
    lambda: PersistenceLandscape(3, 16),
    lambda: BettiCurve(16),
    lambda: PersLay(6, "gaussian", "sum"),
    lambda: PersLay(6, "line", "topk", k=3),
    lambda: PersLay(6, "mlp", "mean"),
    lambda: PersLay(6, "gaussian", "max"),
]


@pytest.mark.parametrize("make", LAYERS)
def test_permutation_and_padding_invariance(make):
    torch.manual_seed(0)
    layer = make().double()
    d = random_diagram(7, 1)
    pts, mask = pad_diagrams([d])
    pts, mask = pts.double(), mask
    perm = torch.randperm(7)
    pts_p, mask_p = pad_diagrams([d[perm]])
    padded, mask_pad = pad_diagrams([d, random_diagram(12, 2)])
    out = layer(pts, mask)
    torch.testing.assert_close(out, layer(pts_p.double(), mask_p))
    torch.testing.assert_close(out[0], layer(padded.double(), mask_pad)[0])


@pytest.mark.parametrize("make", LAYERS)
def test_gradcheck(make):
    torch.manual_seed(0)
    layer = make().double()
    pts, mask = pad_diagrams([random_diagram(5, 3), random_diagram(3, 4)])
    pts = pts.double().requires_grad_(True)
    assert torch.autograd.gradcheck(lambda p: layer(p, mask), (pts,), atol=1e-6)


def test_persistence_image_mass():
    # a single point far from the borders with unit weight puts total mass ~1
    img = PersistenceImage(40, (0, 1), (0, 1), 0.02, weight="none")
    pts, mask = pad_diagrams([torch.tensor([[0.51, 1.02]])])  # birth 0.51, persistence 0.51
    out = img(pts, mask)
    assert out.sum().item() == pytest.approx(1.0, abs=1e-3)
    assert divmod(out[0].argmax().item(), 40) == (20, 20)


def test_landscape_values():
    land = PersistenceLandscape(2, 5, (0.0, 1.0))
    pts, mask = pad_diagrams([torch.tensor([[0.0, 1.0], [0.25, 0.75]])])
    out = land(pts, mask)[0]
    torch.testing.assert_close(out[0], torch.tensor([0.0, 0.25, 0.5, 0.25, 0.0]))
    torch.testing.assert_close(out[1], torch.tensor([0.0, 0.0, 0.25, 0.0, 0.0]))


def test_sliced_wasserstein_properties():
    a, b, c = random_diagram(6, 0), random_diagram(4, 1), random_diagram(9, 2)
    assert sliced_wasserstein(a, a).item() == pytest.approx(0.0, abs=1e-12)
    assert sliced_wasserstein(a, b).item() == pytest.approx(sliced_wasserstein(b, a).item())
    assert sliced_wasserstein(a, c) <= sliced_wasserstein(a, b) + sliced_wasserstein(b, c) + 1e-9
    a.requires_grad_(True)
    sliced_wasserstein(a, b).backward()
    assert torch.isfinite(a.grad).all()


def test_losses():
    d = torch.tensor([[0.0, 1.0], [0.0, 0.5], [0.2, 0.3]])
    assert total_persistence(d, p=1).item() == pytest.approx(1.6)
    top, rest = topk_persistence_loss(d, k=1, p=1)
    assert top.item() == pytest.approx(-1.0) and rest.item() == pytest.approx(0.6)


def test_models_forward_and_learn():
    torch.manual_seed(0)

    # two classes: diagrams with one long bar vs. only short bars
    def sample(label, seed):
        d = random_diagram(10, seed) * 0.3
        if label:
            d = torch.cat([d, torch.tensor([[0.0, 0.9]], dtype=d.dtype)])
        return d.float()

    labels = torch.tensor([i % 2 for i in range(64)])
    dgms = [sample(int(y), i) for i, y in enumerate(labels)]
    batch = [pad_diagrams(dgms), pad_diagrams(dgms)]
    for model in (PersLayClassifier(2), PersistenceImageClassifier(2, resolution=10)):
        opt = torch.optim.Adam(model.parameters(), lr=1e-2)
        for _ in range(60):
            loss = torch.nn.functional.cross_entropy(model(batch), labels)
            opt.zero_grad()
            loss.backward()
            opt.step()
        model.eval()
        acc = (model(batch).argmax(1) == labels).float().mean().item()
        assert acc > 0.95
    pn = PointNet(3)
    assert pn(torch.rand(4, 50, 2)).shape == (4, 3)


def test_orbit_generator():
    from torch_persistence.data import linked_twist_orbits

    o = linked_twist_orbits(4.1, 3, 100, seed=1)
    assert o.shape == (3, 100, 2) and (o >= 0).all() and (o < 1).all()
    np.testing.assert_array_equal(o, linked_twist_orbits(4.1, 3, 100, seed=1))
