"""Classifiers on persistence diagrams and on raw point clouds."""

from __future__ import annotations

import torch
from torch import Tensor, nn

from .vectorize import PersistenceImage, PersLay


def mlp(sizes: list[int], dropout: float = 0.0) -> nn.Sequential:
    layers: list[nn.Module] = []
    for a, b in zip(sizes[:-2], sizes[1:-1], strict=True):
        layers += [nn.Linear(a, b), nn.BatchNorm1d(b), nn.ReLU()]
        if dropout:
            layers.append(nn.Dropout(dropout))
    layers.append(nn.Linear(sizes[-2], sizes[-1]))
    return nn.Sequential(*layers)


class PersLayClassifier(nn.Module):
    """One PersLay branch per homology dimension (Gaussian φ with learnable
    centres, learned weight, sum pooling, plus a top-k branch), concatenated
    and fed to an MLP."""

    def __init__(self, n_classes: int, n_dims: int = 2, q: int = 32, k: int = 5, hidden: int = 128):
        super().__init__()
        self.sum_layers = nn.ModuleList(PersLay(q, "gaussian", "sum") for _ in range(n_dims))
        self.top_layers = nn.ModuleList(PersLay(q, "line", "topk", weight=False, k=k) for _ in range(n_dims))
        width = n_dims * (q + q * k)
        self.norm = nn.BatchNorm1d(width)
        self.head = mlp([width, hidden, hidden, n_classes], dropout=0.1)

    def forward(self, diagrams: list[tuple[Tensor, Tensor]]) -> Tensor:
        feats = []
        for (pts, mask), s, t in zip(diagrams, self.sum_layers, self.top_layers, strict=True):
            feats += [s(pts, mask), t(pts, mask)]
        return self.head(self.norm(torch.cat(feats, 1)))


class PersistenceImageClassifier(nn.Module):
    """Fixed persistence images of each homology dimension, flattened, and an
    MLP (the classical persistence-image pipeline, trained end to end)."""

    def __init__(
        self,
        n_classes: int,
        n_dims: int = 2,
        resolution: int = 20,
        bandwidth: float = 0.02,
        hidden: int = 128,
    ):
        super().__init__()
        self.images = nn.ModuleList(
            PersistenceImage(resolution, (0.0, 1.0), (0.0, 1.0), bandwidth) for _ in range(n_dims)
        )
        width = n_dims * resolution * resolution
        self.norm = nn.BatchNorm1d(width)
        self.head = mlp([width, hidden, hidden, n_classes], dropout=0.1)

    def forward(self, diagrams: list[tuple[Tensor, Tensor]]) -> Tensor:
        feats = [img(pts, mask).flatten(1) for (pts, mask), img in zip(diagrams, self.images, strict=True)]
        return self.head(self.norm(torch.cat(feats, 1)))


class PointNet(nn.Module):
    """A small PointNet (Qi et al., 2017) on raw point clouds: a shared MLP on
    each point, max pooling, and an MLP head. Points on the unit torus are
    embedded as ``(cos 2πx, sin 2πx, cos 2πy, sin 2πy)``."""

    def __init__(self, n_classes: int, width: int = 128, periodic: bool = True):
        super().__init__()
        self.periodic = periodic
        d_in = 4 if periodic else 2
        self.point_mlp = nn.Sequential(
            nn.Conv1d(d_in, 64, 1),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Conv1d(64, width, 1),
            nn.BatchNorm1d(width),
            nn.ReLU(),
            nn.Conv1d(width, 2 * width, 1),
            nn.BatchNorm1d(2 * width),
            nn.ReLU(),
        )
        self.head = mlp([2 * width, width, n_classes], dropout=0.2)

    def forward(self, points: Tensor) -> Tensor:
        if self.periodic:
            a = 2 * torch.pi * points
            points = torch.cat([a.cos(), a.sin()], -1)
        h = self.point_mlp(points.transpose(1, 2))  # [B, C, N]
        return self.head(h.max(dim=2).values)
