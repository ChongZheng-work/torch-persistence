"""Topological losses on (differentiable) persistence diagrams."""

from __future__ import annotations

import torch
from torch import Tensor


def persistence(dgm: Tensor) -> Tensor:
    return dgm[:, 1] - dgm[:, 0]


def total_persistence(dgm: Tensor, p: float = 2.0) -> Tensor:
    """``Σ (d - b)^p`` over the finite points of a diagram."""
    if len(dgm) == 0:
        return dgm.new_zeros(())
    pers = persistence(dgm)
    pers = pers[torch.isfinite(pers)]
    return (pers**p).sum()


def topk_persistence_loss(dgm: Tensor, k: int, p: float = 2.0) -> tuple[Tensor, Tensor]:
    """Split a diagram into its ``k`` most persistent points and the rest.

    Returns ``(-Σ_top (d-b)^p, Σ_rest (d-b)^p)``. Minimizing the first term
    makes ``k`` features prominent; minimizing the second removes the others.
    Together they push the diagram towards exactly ``k`` features — e.g. a
    point cloud with exactly one loop.
    """
    if len(dgm) == 0:
        z = dgm.new_zeros(())
        return z, z
    pers = persistence(dgm)
    order = torch.argsort(pers, descending=True)
    top, rest = pers[order[:k]], pers[order[k:]]
    return -(top**p).sum(), (rest**p).sum()
