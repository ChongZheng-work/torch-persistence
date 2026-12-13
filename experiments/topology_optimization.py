"""Gradient descent on topology.

1. Points: move 60 random points so that their Vietoris–Rips filtration has
   exactly one prominent loop (maximize the most persistent H1 class, shrink
   all others).
2. Images: a ring observed with a gap, spurious blobs and noise. Blurring
   removes the blobs but also breaks the ring; adding a topological prior
   (stay close to the blurred image while keeping exactly one superlevel-set
   component and one hole) restores the correct topology.

    python experiments/topology_optimization.py   # writes figures/ and results/
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from torch_persistence import cubical_diagrams, persistence, rips_diagrams, topk_persistence_loss

ROOT = Path(__file__).resolve().parents[1]
INK, ACCENT, MUTED = "#1f3b57", "#d1495b", "#8a9bb0"


def optimize_points(steps: int = 400, seed: int = 0):
    torch.manual_seed(seed)
    X0 = torch.rand(60, 2) * 2 - 1
    X = X0.clone().requires_grad_(True)
    opt = torch.optim.Adam([X], lr=0.01)
    hist = []
    for _ in range(steps):
        _, d1 = rips_diagrams(X, max_dim=1)
        top, rest = topk_persistence_loss(d1, k=1)
        box = torch.relu(X.abs() - 1).pow(2).sum()
        loss = top + rest + box
        opt.zero_grad()
        loss.backward()
        opt.step()
        p = persistence(d1.detach())
        hist.append(
            (
                float(p.max()) if len(p) else 0.0,
                float(p.sort(descending=True).values[1:].sum()) if len(p) > 1 else 0.0,
            )
        )
    return X0, X.detach(), np.array(hist)


def ring_image(n: int = 48, noise: float = 0.3, seed: int = 0):
    """Ground truth: a ring. Observation: the ring with a faint gap, three
    bright spurious blobs, and Gaussian noise."""
    g = torch.Generator().manual_seed(seed)
    yy, xx = torch.meshgrid(torch.linspace(-1, 1, n), torch.linspace(-1, 1, n), indexing="ij")
    r = (xx**2 + yy**2).sqrt()
    theta = torch.atan2(yy, xx)
    clean = torch.exp(-((r - 0.55) ** 2) / (2 * 0.08**2))
    ring = clean * (1 - 0.75 * torch.exp(-(theta**2) / (2 * 0.15**2)))  # faint gap at angle 0
    blobs = sum(
        torch.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * 0.06**2))
        for cx, cy in [(0.0, 0.0), (-0.75, 0.75), (0.8, -0.8)]
    )
    noisy = ring + blobs + noise * torch.randn(n, n, generator=g)
    return clean, noisy


def betti_at(img: torch.Tensor, level: float = 0.5) -> tuple[int, int]:
    """Betti numbers of the superlevel set {img > level} (persistence-based count)."""
    d0, d1 = cubical_diagrams(img.detach(), superlevel=True)
    # superlevel diagrams are reported as (birth, death) with birth >= death in value
    b0 = 1 + int(((d0[:, 0] > level) & (d0[:, 1] <= level)).sum())
    b1 = int(((d1[:, 0] > level) & (d1[:, 1] <= level)).sum())
    return b0, b1


def topological_prior(x: torch.Tensor) -> torch.Tensor:
    """Penalty for every superlevel-set component and hole except one of each,
    plus a reward for the persistence of the main hole."""
    d0, d1 = cubical_diagrams(x, superlevel=True)
    loss = (d0[:, 0] - d0[:, 1]).pow(2).sum()  # extra components (the essential one is not listed)
    if len(d1):
        p1 = (d1[:, 0] - d1[:, 1]).pow(2)
        top = p1.max()
        loss = loss + (p1.sum() - top) - top
    return loss


def denoise(target: torch.Tensor, lam: float = 0.05, steps: int = 500):
    """``argmin_x ||x - target||^2 + lam * topological_prior(x)`` by Adam."""
    x = target.clone().requires_grad_(True)
    opt = torch.optim.Adam([x], lr=0.01)
    for _ in range(steps):
        loss = (x - target).pow(2).sum() + lam * x.numel() * topological_prior(x) / 100
        opt.zero_grad()
        loss.backward()
        opt.step()
    return x.detach()


def main() -> None:
    (ROOT / "figures").mkdir(exist_ok=True)
    (ROOT / "results").mkdir(exist_ok=True)
    X0, X, hist = optimize_points()
    clean, noisy = ring_image()
    blurred = torch.nn.functional.avg_pool2d(noisy[None, None], 5, 1, 2)[0, 0]
    den = denoise(blurred)
    stats = {
        "points": {
            "initial_top_h1": float(hist[0, 0]),
            "final_top_h1": float(hist[-1, 0]),
            "initial_other_h1": float(hist[0, 1]),
            "final_other_h1": float(hist[-1, 1]),
        },
        "images": {
            name: dict(zip(("b0", "b1"), betti_at(img), strict=True))
            for name, img in [
                ("clean", clean),
                ("noisy", noisy),
                ("box_blur", blurred),
                ("blur_plus_topological_prior", den),
            ]
        },
    }
    (ROOT / "results" / "topology_optimization.json").write_text(json.dumps(stats, indent=1) + "\n")
    print(json.dumps(stats, indent=1))

    plt.rcParams.update(
        {
            "font.size": 9,
            "axes.titlesize": 9,
            "axes.labelsize": 9,
            "xtick.labelsize": 7,
            "ytick.labelsize": 7,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.titlelocation": "left",
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
        }
    )
    fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.5), gridspec_kw={"width_ratios": [1, 1, 1.35]})
    lim = max(1.0, float(X.abs().max()), float(X0.abs().max())) + 0.06
    for a, P, title in [(ax[0], X0, "60 random points"), (ax[1], X, f"after {len(hist)} Adam steps")]:
        a.plot([-1, 1, 1, -1, -1], [-1, -1, 1, 1, -1], color=MUTED, lw=0.6)
        a.scatter(P[:, 0], P[:, 1], s=8, color=INK, zorder=3)
        a.set_aspect("equal")
        a.set_xlim(-lim, lim)
        a.set_ylim(-lim, lim)
        a.set_title(title)
        a.axis("off")
    steps = np.arange(len(hist))
    ax[2].plot(steps, hist[:, 0], color=ACCENT, lw=1.5)
    ax[2].plot(steps, hist[:, 1], color=MUTED, lw=1.5, ls="--")
    ax[2].text(15, 0.75 * hist[:, 0].max(), "most persistent loop", color=ACCENT, va="bottom", fontsize=8)
    ax[2].text(
        steps[-1],
        hist[-1, 1] + 0.1,
        "all other loops (sum)",
        color="#5f6f82",
        ha="right",
        va="bottom",
        fontsize=8,
    )
    ax[2].set_xlabel("gradient step")
    ax[2].set_ylabel("H1 persistence")
    ax[2].set_title("One loop grows, every other loop dies")
    ax[2].margins(x=0.02, y=0.04)
    fig.tight_layout(w_pad=1.0)
    fig.savefig(ROOT / "figures" / "points_one_loop.png")

    fig, ax = plt.subplots(1, 4, figsize=(7.2, 2.35))
    for a, img, name in [
        (ax[0], clean, "clean"),
        (ax[1], noisy, "observed"),
        (ax[2], blurred, "box blur"),
        (ax[3], den, "blur + topological prior"),
    ]:
        b0, b1 = betti_at(img)
        a.imshow(img.numpy(), cmap="gray", vmin=-0.5, vmax=1.5)
        a.set_title(f"{name}\nβ0 = {b0}, β1 = {b1}", fontsize=8)
        a.axis("off")
    fig.suptitle(
        "Blurring removes the noise but opens the ring; the topological prior closes it\n"
        "(Betti numbers of the superlevel set {x > 0.5})",
        x=0.01,
        ha="left",
        fontsize=9,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(ROOT / "figures" / "ring_denoising.png")


if __name__ == "__main__":
    main()
