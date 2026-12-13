"""Turning persistence diagrams into vectors, as differentiable modules.

Diagrams have different numbers of points, so batches are represented as a
padded tensor ``[B, N, 2]`` of (birth, death) pairs with a boolean mask
``[B, N]`` (see :func:`pad_diagrams`).
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import torch
from torch import Tensor, nn


def pad_diagrams(diagrams: Sequence[Tensor], max_points: int | None = None) -> tuple[Tensor, Tensor]:
    """Stack diagrams into ``(points [B, N, 2], mask [B, N])``. With
    ``max_points``, keep the ``max_points`` most persistent points of each."""
    ds = []
    for d in diagrams:
        d = torch.as_tensor(d, dtype=torch.float32).reshape(-1, 2)
        if max_points is not None and len(d) > max_points:
            keep = torch.topk(d[:, 1] - d[:, 0], max_points).indices
            d = d[keep]
        ds.append(d)
    n = max(1, max((len(d) for d in ds), default=1))
    pts = torch.zeros(len(ds), n, 2, dtype=ds[0].dtype if ds else torch.float32)
    mask = torch.zeros(len(ds), n, dtype=torch.bool)
    for i, d in enumerate(ds):
        pts[i, : len(d)] = d
        mask[i, : len(d)] = True
    return pts, mask


def birth_persistence(points: Tensor) -> Tensor:
    """(birth, death) -> (birth, persistence)."""
    return torch.stack([points[..., 0], points[..., 1] - points[..., 0]], dim=-1)


class PersistenceImage(nn.Module):
    """Persistence images (Adams et al., 2017).

    Each point ``(b, p)`` in birth–persistence coordinates contributes a
    Gaussian of width ``bandwidth`` weighted by ``w(p) = p / p_max`` (clipped),
    integrated over the pixels of a ``resolution × resolution`` grid on
    ``[0, birth_max] × [0, pers_max]``. The bandwidth can be learned.
    """

    def __init__(
        self,
        resolution: int = 20,
        birth_range=(0.0, 1.0),
        pers_range=(0.0, 1.0),
        bandwidth: float = 0.05,
        learn_bandwidth: bool = False,
        weight: str = "linear",
    ):
        super().__init__()
        self.resolution = resolution
        self.birth_range = birth_range
        self.pers_range = pers_range
        log_bw = torch.tensor(math.log(bandwidth))
        self.log_bandwidth = nn.Parameter(log_bw) if learn_bandwidth else nn.Buffer(log_bw)
        self.weight = weight
        edges_b = torch.linspace(*birth_range, resolution + 1)
        edges_p = torch.linspace(*pers_range, resolution + 1)
        self.register_buffer("edges_b", edges_b)
        self.register_buffer("edges_p", edges_p)

    def forward(self, points: Tensor, mask: Tensor) -> Tensor:
        bp = birth_persistence(points)
        sigma = self.log_bandwidth.exp()

        def mass(edges: Tensor, x: Tensor) -> Tensor:  # [B, N, R]: Gaussian mass in each bin
            z = (edges[None, None, :] - x[..., None]) / (sigma * math.sqrt(2.0))
            cdf = 0.5 * (1 + torch.erf(z))
            return cdf[..., 1:] - cdf[..., :-1]

        mb = mass(self.edges_b, bp[..., 0])
        mp = mass(self.edges_p, bp[..., 1])
        if self.weight == "linear":
            w = (bp[..., 1] / self.pers_range[1]).clamp(0, 1)
        else:
            w = torch.ones_like(bp[..., 1])
        w = w * mask
        return torch.einsum("bn,bni,bnj->bij", w, mb, mp)


class PersistenceLandscape(nn.Module):
    """The first ``k`` persistence landscapes (Bubenik, 2015) sampled at
    ``resolution`` points of ``t_range``; output ``[B, k, resolution]``."""

    def __init__(self, k: int = 5, resolution: int = 50, t_range=(0.0, 1.0)):
        super().__init__()
        self.k = k
        self.register_buffer("t", torch.linspace(*t_range, resolution))

    def forward(self, points: Tensor, mask: Tensor) -> Tensor:
        b, d = points[..., 0:1], points[..., 1:2]
        tent = torch.minimum(self.t - b, d - self.t).clamp(min=0) * mask[..., None]  # [B, N, R]
        k = min(self.k, tent.shape[1])
        top = torch.topk(tent, k, dim=1).values  # [B, k, R]
        if k < self.k:
            top = torch.cat([top, top.new_zeros(top.shape[0], self.k - k, top.shape[2])], dim=1)
        return top


class BettiCurve(nn.Module):
    """A smoothed Betti curve: ``β(t) ≈ #{(b, d): b ≤ t < d}``, with the step
    replaced by a sigmoid of width ``temperature`` so that it is differentiable."""

    def __init__(self, resolution: int = 50, t_range=(0.0, 1.0), temperature: float = 0.01):
        super().__init__()
        self.temperature = temperature
        self.register_buffer("t", torch.linspace(*t_range, resolution))

    def forward(self, points: Tensor, mask: Tensor) -> Tensor:
        s = torch.sigmoid((self.t - points[..., 0:1]) / self.temperature)
        e = torch.sigmoid((points[..., 1:2] - self.t) / self.temperature)
        return (s * e * mask[..., None]).sum(dim=1)


class PersLay(nn.Module):
    """A permutation-invariant layer for diagrams (Carrière et al., 2020):
    ``Σ_p w(p) φ(p)`` (or another pooling) with a learnable point
    transformation ``φ`` and weight ``w``.

    ``phi`` is ``"gaussian"`` (``q`` Gaussian bumps with learnable centres and
    widths), ``"line"`` (projections on ``q`` learnable lines), or ``"mlp"``.
    ``pooling`` is ``"sum"``, ``"mean"``, ``"max"`` or ``"topk"``.
    """

    def __init__(
        self,
        q: int = 32,
        phi: str = "gaussian",
        pooling: str = "sum",
        weight: bool = True,
        k: int = 5,
        init_range=(0.0, 1.0),
    ):
        super().__init__()
        self.phi_kind, self.pooling, self.k, self.q = phi, pooling, k, q
        lo, hi = init_range
        if phi == "gaussian":
            self.centres = nn.Parameter(lo + (hi - lo) * torch.rand(q, 2))
            self.log_widths = nn.Parameter(torch.full((q, 2), math.log(0.1 * (hi - lo) + 1e-6)))
        elif phi == "line":
            self.lines = nn.Parameter(torch.randn(q, 2))
            self.offsets = nn.Parameter(torch.zeros(q))
        elif phi == "mlp":
            self.mlp = nn.Sequential(nn.Linear(2, 64), nn.ReLU(), nn.Linear(64, q))
        else:
            raise ValueError(f"unknown phi {phi!r}")
        self.weight = nn.Sequential(nn.Linear(2, 16), nn.ReLU(), nn.Linear(16, 1)) if weight else None
        self.out_dim = q * (k if pooling == "topk" else 1)

    def phi(self, bp: Tensor) -> Tensor:
        if self.phi_kind == "gaussian":
            z = (bp[..., None, :] - self.centres) / self.log_widths.exp()
            return torch.exp(-0.5 * (z**2).sum(-1))
        if self.phi_kind == "line":
            return bp @ self.lines.t() + self.offsets
        return self.mlp(bp)

    def forward(self, points: Tensor, mask: Tensor) -> Tensor:
        bp = birth_persistence(points)
        h = self.phi(bp)  # [B, N, q]
        if self.weight is not None:
            h = h * self.weight(bp)
        m = mask[..., None]
        if self.pooling == "sum":
            return (h * m).sum(1)
        if self.pooling == "mean":
            return (h * m).sum(1) / m.sum(1).clamp(min=1)
        neg = torch.finfo(h.dtype).min
        h = h.masked_fill(~m, neg)
        if self.pooling == "max":
            out = h.max(1).values
            return torch.where(out == neg, torch.zeros_like(out), out)
        k = min(self.k, h.shape[1])
        top = torch.topk(h, k, dim=1).values
        top = torch.where(top == neg, torch.zeros_like(top), top)
        if k < self.k:
            top = torch.cat([top, top.new_zeros(top.shape[0], self.k - k, top.shape[2])], dim=1)
        return top.flatten(1)


def sliced_wasserstein(d1: Tensor, d2: Tensor, n_directions: int = 50) -> Tensor:
    """Sliced Wasserstein distance between two diagrams (Carrière et al.,
    2017), differentiable in both. Each diagram is augmented with the diagonal
    projections of the other's points so that the projected multisets have
    equal size."""

    def diag(d: Tensor) -> Tensor:
        m = d.mean(1, keepdim=True)
        return m.expand(-1, 2)

    a = torch.cat([d1, diag(d2)], 0)
    b = torch.cat([d2, diag(d1)], 0)
    theta = torch.linspace(-math.pi / 2, math.pi / 2, n_directions + 1, device=d1.device)[:-1]
    dirs = torch.stack([torch.cos(theta), torch.sin(theta)], 1).to(d1.dtype)
    pa = torch.sort(a @ dirs.t(), dim=0).values
    pb = torch.sort(b @ dirs.t(), dim=0).values
    return (pa - pb).abs().sum(0).mean() / math.pi
