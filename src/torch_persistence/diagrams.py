"""Persistence diagrams that carry gradients.

Persistent homology is computed combinatorially (with GUDHI), but every
birth and death value equals the filtration value of one simplex, which is a
differentiable function of the input. We ask GUDHI *which* simplex creates and
which destroys each feature, then read those values off a tensor computed in
PyTorch, so ``loss.backward()`` flows back to the point coordinates or pixel
intensities. This is the approach of Gabrielsson et al. (2020) and of the
TensorFlow layers in GUDHI.
"""

from __future__ import annotations

import math

import gudhi
import numpy as np
import torch
from torch import Tensor


def _idx(a, cols: int) -> torch.Tensor:
    arr = np.asarray(a, dtype=np.int64).reshape(-1, cols)
    return torch.from_numpy(arr)


def rips_diagrams(
    X: Tensor,
    max_dim: int = 1,
    max_edge_length: float = math.inf,
    essential: bool = False,
) -> list[Tensor]:
    """Vietoris–Rips persistence diagrams ``[D_0, ..., D_max_dim]`` of a point
    cloud ``X`` (``n × d``), each an ``m × 2`` tensor of (birth, death) pairs
    that is differentiable with respect to ``X``.

    Births in dimension 0 are 0. Essential classes (infinite death) are
    omitted unless ``essential=True``, in which case their death is ``inf``.
    """
    if X.dim() != 2:
        raise ValueError("X must be an n x d tensor")
    D = torch.cdist(X, X)
    return rips_diagrams_from_distances(D, max_dim, max_edge_length, essential)


def rips_diagrams_from_distances(
    D: Tensor,
    max_dim: int = 1,
    max_edge_length: float = math.inf,
    essential: bool = False,
) -> list[Tensor]:
    """As :func:`rips_diagrams`, for a (differentiable) distance matrix."""
    Dn = D.detach().cpu().double().numpy()
    rc = gudhi.RipsComplex(distance_matrix=Dn, max_edge_length=max_edge_length)
    st = rc.create_simplex_tree(max_dimension=max_dim + 1)
    st.compute_persistence(persistence_dim_max=True)
    reg0, reg_hi, ess0, ess_hi = st.flag_persistence_generators()
    dev = D.device
    out: list[Tensor] = []
    g0 = _idx(reg0, 3).to(dev)
    deaths = D[g0[:, 1], g0[:, 2]]
    dg = torch.stack([torch.zeros_like(deaths), deaths], dim=1)
    if essential and len(ess0):
        n = len(np.asarray(ess0))
        inf = torch.full((n,), math.inf, dtype=D.dtype, device=dev)
        dg = torch.cat([dg, torch.stack([torch.zeros_like(inf), inf], 1)])
    out.append(dg)
    for k in range(1, max_dim + 1):
        g = _idx(reg_hi[k - 1], 4).to(dev) if k - 1 < len(reg_hi) else torch.zeros((0, 4), dtype=torch.long)
        b = D[g[:, 0], g[:, 1]]
        d = D[g[:, 2], g[:, 3]]
        dg = torch.stack([b, d], dim=1)
        if essential and k - 1 < len(ess_hi) and len(ess_hi[k - 1]):
            e = _idx(ess_hi[k - 1], 2).to(dev)
            b = D[e[:, 0], e[:, 1]]
            dg = torch.cat([dg, torch.stack([b, torch.full_like(b, math.inf)], 1)])
        out.append(dg)
    return out


def _fortran_flat(x: Tensor) -> Tensor:
    """Flatten in GUDHI's cell order (first axis varies fastest)."""
    return x.permute(*reversed(range(x.dim()))).reshape(-1)


def cubical_diagrams(image: Tensor, max_dim: int | None = None, superlevel: bool = False) -> list[Tensor]:
    """Sublevel-set (or superlevel-set) persistence diagrams of an image,
    differentiable with respect to the pixel values. Essential classes are
    omitted. Returns ``[D_0, ..., D_{max_dim}]`` of (birth, death) values; for
    superlevel sets a class is born at a *higher* value than it dies, so there
    ``birth >= death`` and the persistence is ``birth - death``."""
    f = -image if superlevel else image
    cc = gudhi.CubicalComplex(top_dimensional_cells=f.detach().cpu().double().numpy())
    cc.compute_persistence()
    reg, _ = cc.cofaces_of_persistence_pairs()
    flat = _fortran_flat(f)
    max_dim = image.dim() - 1 if max_dim is None else max_dim
    out = []
    for k in range(max_dim + 1):
        idx = _idx(reg[k], 2).to(image.device) if k < len(reg) else torch.zeros((0, 2), dtype=torch.long)
        dg = torch.stack([flat[idx[:, 0]], flat[idx[:, 1]]], dim=1)
        out.append(-dg if superlevel else dg)
    return out


def alpha_diagrams(points: np.ndarray, max_dim: int = 1) -> list[np.ndarray]:
    """Alpha-complex persistence diagrams (no gradients; fast in low
    dimension). Filtration values are radii (square roots of GUDHI's
    squared radii); essential classes are dropped."""
    st = gudhi.AlphaComplex(points=points).create_simplex_tree()
    st.compute_persistence()
    out = []
    for k in range(max_dim + 1):
        dg = st.persistence_intervals_in_dimension(k)
        dg = dg[np.isfinite(dg[:, 1])] if len(dg) else np.zeros((0, 2))
        out.append(np.sqrt(np.maximum(dg, 0.0)))
    return out
