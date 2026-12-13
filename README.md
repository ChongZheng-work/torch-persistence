# torch-persistence

[![CI](https://github.com/ChongZheng-work/torch-persistence/actions/workflows/ci.yml/badge.svg)](https://github.com/ChongZheng-work/torch-persistence/actions/workflows/ci.yml)

**Differentiable persistent homology and learnable persistence-diagram layers for PyTorch.**

Persistent homology summarizes the shape of data (connected components, loops,
voids) across scales as a *persistence diagram*. This package makes those
diagrams first-class PyTorch tensors:

* **Differentiable diagrams.** Vietoris–Rips diagrams of point clouds and
  cubical (sub/superlevel) diagrams of images, with gradients flowing back to
  the point coordinates or pixel values. The combinatorics come from
  [GUDHI](https://gudhi.inria.fr/); every birth and death value is then
  *gathered* from the input tensor, so autograd does the rest.
* **Learnable vectorizations.** Persistence images (with a learnable
  bandwidth), landscapes, Betti curves, and
  [PersLay](https://arxiv.org/abs/1904.09378), a permutation-invariant DeepSets
  layer for diagrams, all as `nn.Module`s that work on padded batches.
* **Topological losses.** Total persistence, top-*k* persistence and a sliced
  Wasserstein distance between diagrams.

It comes with two experiments: a classification benchmark (ORBIT5K), where
the diagram layers are compared honestly against a point-cloud network, and
gradient descent *on topology*.

## Experiments

### ORBIT5K: persistence diagrams vs. a point-cloud network

[ORBIT5K](https://arxiv.org/abs/1904.09378) has 5 classes × 1000 orbits of the
linked twist map
x ↦ x + r·y(1 − y), y ↦ y + r·x(1 − x) (mod 1), one class per parameter
r ∈ {2.5, 3.5, 4.0, 4.1, 4.3}, 1000 points per orbit. The classes differ in
where an orbit leaves holes, which is what persistent homology measures, and
in how densely it covers the rest of the square.

| model | input | test accuracy (mean ± std) | parameters | epochs | splits | median train time / split |
|---|---|---|---|---|---|---|
| PersLay (H0 + H1 diagrams) | persistence diagrams | 89.3 ± 0.9 % | 68,295 | 60 | 5 | 176 s |
| Persistence images + MLP | persistence diagrams | 90.3 ± 0.9 % | 121,797 | 60 | 5 | 34 s |
| PointNet, torus embedding (cos, sin) | point cloud | 99.3 ± 0.2 % | 76,357 | 25 | 5 | 417 s |
| PointNet, raw (x, y) | point cloud | 98.6 ± 0.3 % | 76,229 | 25 | 3 | 902 s |

**What this shows.** The two diagram-based classifiers reach 89–90 %, in line
with (slightly above) the 87.7 % reported in the PersLay paper. But a small
PointNet on the raw points does much better: 98.6 % on plain (x, y)
coordinates and 99.3 % when each point is embedded on the torus. So on ORBIT5K
persistence diagrams are a compact, interpretable summary (at most 400
(birth, death) pairs per homology dimension instead of 1,000 points), not the
strongest classifier: they record where an orbit leaves holes, but drop how
densely it covers the rest of the square, which a point-cloud network sees
directly. A
strong non-topological baseline is worth running before using this benchmark
as evidence for topological features.

Protocol. Each split is a random 70/30 train/test split of the 5,000 orbits;
models are trained for a fixed number of epochs and the final test accuracy is
reported (no model selection on the test set). The diagrams are H0 and H1
diagrams of the alpha filtration, scaled by the largest death value in the
training split, with the 400 most persistent points kept. The PersLay
classifier uses Gaussian and line point transforms with sum and top-*k*
pooling. Everything runs on a 2-core CPU: `python experiments/orbit5k.py`
(results in `results/`); the raw-(x, y) PointNet ablation
(`--models pointnet-plain --splits 3`) ran on one thread next to other jobs,
so its time is not comparable.

### Gradient descent on topology

`python experiments/topology_optimization.py`

**Points.** 60 random points are moved by Adam on the loss
*− (persistence of the most persistent H1 class)² + Σ (persistence of every
other H1 class)²*, computed from their Rips diagram:

![points](figures/points_one_loop.png)

The most persistent loop grows from 0.13 to 1.83 while the summed persistence
of all other loops falls from 0.30 to 0.001: the points spread out along the
boundary of the box that a penalty keeps them in.

**Images.** A ring is observed with a faint gap, three bright blobs and noise.
A box blur removes the blobs and the noise but also opens the ring. Adding a
*topological prior* to the blurred image, i.e. solving
argmin‖x − blurred‖² + λ·(penalty on every superlevel component and hole except
one of each), restores the right topology while staying close to the blurred
image (it also darkens one pixel inside the ring, which makes the hole more
persistent):

![ring](figures/ring_denoising.png)

## Usage

```python
import torch
from torch_persistence import rips_diagrams, cubical_diagrams, PersLay, pad_diagrams, topk_persistence_loss

X = torch.randn(100, 2, requires_grad=True)
d0, d1 = rips_diagrams(X, max_dim=1)          # [n_i, 2] tensors of (birth, death)
top, rest = topk_persistence_loss(d1, k=1)    # make one loop, kill the others
(top + rest).backward()                       # gradients w.r.t. the coordinates

img = torch.rand(64, 64, requires_grad=True)
h0, h1 = cubical_diagrams(img, superlevel=True)

# batches of diagrams of different sizes
points, mask = pad_diagrams([d1.detach(), d1.detach()[:3]])
layer = PersLay(q=32, phi="gaussian", pooling="sum")
features = layer(points, mask)                # [2, 32], permutation invariant
```

| module | what it contains |
|---|---|
| `diagrams` | `rips_diagrams`, `rips_diagrams_from_distances`, `cubical_diagrams` (sub/superlevel), `alpha_diagrams` (fast, not differentiable; for datasets) |
| `vectorize` | `pad_diagrams`, `PersistenceImage`, `PersistenceLandscape`, `BettiCurve`, `PersLay`, `sliced_wasserstein` |
| `losses` | `persistence`, `total_persistence`, `topk_persistence_loss` |
| `models` | `PersLayClassifier`, `PersistenceImageClassifier`, `PointNet` |
| `data` | `linked_twist_orbits`, `orbit_dataset` (ORBIT5K, cached) |

### How the gradients work

For a fixed input in general position, the persistence pairing is locally
constant: each finite birth and death value equals the filtration value of one
specific simplex (for Rips: the length of one edge; for cubical complexes: the
value of one pixel). The code asks GUDHI for those simplices
(`flag_persistence_generators`, `cofaces_of_persistence_pairs`) and indexes the
input with them, so the diagram is a differentiable function of the input
almost everywhere, as in
[Gabrielsson et al. (2020)](https://arxiv.org/abs/1905.12200) and
[Carrière et al. (2021)](https://arxiv.org/abs/2010.08356).

## Tests

`pytest` checks the diagrams against GUDHI's own (Rips in dimensions 0–2,
essential classes, sub- and superlevel cubical), the gradients against finite
differences, permutation and padding invariance and `gradcheck` for every
layer, and that the models can learn a toy task.

## Install

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu   # or a CUDA build
pip install -e ".[dev,experiments]"
pytest
```

## Related

* [discrete-morse-py](https://github.com/ChongZheng-work/discrete-morse-py): computational discrete Morse theory
* [learning-homology](https://github.com/ChongZheng-work/learning-homology): can graph neural networks learn homology?
* [discrete-morse-lean](https://github.com/ChongZheng-work/discrete-morse-lean): Lean 4 formalization

Apache-2.0 · Chong Zheng
