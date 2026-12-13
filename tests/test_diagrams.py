import gudhi
import numpy as np
import pytest
import torch

from torch_persistence import alpha_diagrams, cubical_diagrams, rips_diagrams


def _sorted(d):
    d = np.asarray(d, dtype=float).reshape(-1, 2)
    return d[np.lexsort((d[:, 1], d[:, 0]))]


def _gudhi_rips(X, dim):
    st = gudhi.RipsComplex(points=X).create_simplex_tree(max_dimension=dim + 1)
    st.compute_persistence()
    out = []
    for k in range(dim + 1):
        d = st.persistence_intervals_in_dimension(k)
        out.append(d[np.isfinite(d[:, 1])] if len(d) else np.zeros((0, 2)))
    return out


@pytest.mark.parametrize("seed", range(5))
def test_rips_matches_gudhi(seed):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(25, 3))
    ours = rips_diagrams(torch.tensor(X), max_dim=2)
    ref = _gudhi_rips(X, 2)
    for a, b in zip(ours, ref, strict=True):
        np.testing.assert_allclose(_sorted(a.detach().numpy()), _sorted(b), atol=1e-9)


def test_rips_essential_classes():
    t = np.linspace(0, 2 * np.pi, 12, endpoint=False)
    X = torch.tensor(np.c_[np.cos(t), np.sin(t)])
    d0, d1 = rips_diagrams(X, 1, essential=True)
    assert torch.isinf(d0[:, 1]).sum() == 1  # one connected component lives forever
    assert len(d1) == 1 and torch.isfinite(d1[:, 1]).all()  # the circle dies when filled


def test_rips_gradient_matches_finite_differences():
    rng = np.random.default_rng(3)
    X0 = rng.normal(size=(15, 2))

    def f(X):
        d0, d1 = rips_diagrams(X, 1)
        return (d0[:, 1] ** 2).sum() + ((d1[:, 1] - d1[:, 0]) ** 2).sum()

    X = torch.tensor(X0, requires_grad=True)
    f(X).backward()
    eps = 1e-6
    num = np.zeros_like(X0)
    for i in range(X0.shape[0]):
        for j in range(2):
            Xp, Xm = X0.copy(), X0.copy()
            Xp[i, j] += eps
            Xm[i, j] -= eps
            num[i, j] = (f(torch.tensor(Xp)).item() - f(torch.tensor(Xm)).item()) / (2 * eps)
    np.testing.assert_allclose(X.grad.numpy(), num, atol=1e-5)


@pytest.mark.parametrize("superlevel", [False, True])
def test_cubical_matches_gudhi_and_has_pixel_gradients(superlevel):
    rng = np.random.default_rng(0)
    img = rng.random((9, 13))
    x = torch.tensor(img, requires_grad=True)
    ours = cubical_diagrams(x, superlevel=superlevel)
    cc = gudhi.CubicalComplex(top_dimensional_cells=-img if superlevel else img)
    cc.compute_persistence()
    for k, d in enumerate(ours):
        ref = cc.persistence_intervals_in_dimension(k)
        ref = ref[np.isfinite(ref[:, 1])]
        if superlevel:
            ref = -ref
            assert (d[:, 0] >= d[:, 1]).all()
        np.testing.assert_allclose(_sorted(d.detach().numpy()), _sorted(ref))
    # the gradient of a sum of birth values is an indicator of the birth pixels
    ours[0][:, 0].sum().backward()
    g = x.grad.numpy()
    assert set(np.unique(g)) <= {0.0, 1.0, -1.0}
    assert np.abs(g).sum() == len(ours[0]) or len(set(ours[0][:, 0].tolist())) < len(ours[0])


def test_alpha_diagrams_on_a_circle():
    t = np.linspace(0, 2 * np.pi, 60, endpoint=False)
    d0, d1 = alpha_diagrams(np.c_[np.cos(t), np.sin(t)])
    assert len(d1) >= 1
    top = d1[np.argmax(d1[:, 1] - d1[:, 0])]
    assert top[1] == pytest.approx(1.0, abs=1e-6)  # alpha radius of the unit circle
