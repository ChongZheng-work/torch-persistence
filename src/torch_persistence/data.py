"""Synthetic datasets."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from .diagrams import alpha_diagrams

ORBIT_PARAMETERS = (2.5, 3.5, 4.0, 4.1, 4.3)


def linked_twist_orbits(r: float, n_orbits: int, n_points: int = 1000, seed: int = 0) -> np.ndarray:
    """Orbits of the linked twist map on the unit torus (Adams et al., 2017):

        x_{k+1} = x_k + r y_k (1 - y_k)  mod 1
        y_{k+1} = y_k + r x_{k+1} (1 - x_{k+1})  mod 1

    from uniformly random starting points. Returns ``[n_orbits, n_points, 2]``.
    """
    rng = np.random.default_rng(seed)
    x, y = rng.random(n_orbits), rng.random(n_orbits)
    out = np.empty((n_orbits, n_points, 2))
    for k in range(n_points):
        x = (x + r * y * (1 - y)) % 1.0
        y = (y + r * x * (1 - x)) % 1.0
        out[:, k, 0], out[:, k, 1] = x, y
    return out


def _diagrams(points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    d0, d1 = alpha_diagrams(points, 1)
    return d0.astype(np.float32), d1.astype(np.float32)


def orbit_dataset(
    n_per_class: int = 1000,
    n_points: int = 1000,
    seed: int = 0,
    cache: str | Path | None = None,
    workers: int = 2,
) -> dict:
    """ORBIT5K (with the defaults): ``5 × 1000`` orbits of 1000 points, their
    H0 and H1 alpha-complex persistence diagrams, and labels 0–4 for
    ``r ∈ {2.5, 3.5, 4.0, 4.1, 4.3}``."""
    if cache is not None and Path(cache).exists():
        z = np.load(cache, allow_pickle=True)
        return {k: z[k] for k in z.files}
    pts = np.concatenate(
        [
            linked_twist_orbits(r, n_per_class, n_points, seed=seed * 100 + i)
            for i, r in enumerate(ORBIT_PARAMETERS)
        ]
    )
    labels = np.repeat(np.arange(len(ORBIT_PARAMETERS)), n_per_class)
    with ProcessPoolExecutor(workers) as ex:
        dgms = list(ex.map(_diagrams, pts, chunksize=50))
    d0 = np.empty(len(dgms), dtype=object)
    d1 = np.empty(len(dgms), dtype=object)
    for i, (a, b) in enumerate(dgms):
        d0[i], d1[i] = a, b
    data = {"points": pts.astype(np.float32), "labels": labels, "dgm0": d0, "dgm1": d1}
    if cache is not None:
        Path(cache).parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache, **data)
    return data
