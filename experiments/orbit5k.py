"""ORBIT5K: classify orbits of the linked twist map by their parameter r.

    python experiments/orbit5k.py                     # all models, 5 splits
    python experiments/orbit5k.py --models perslay --splits 1 --epochs 20

Each split is a random 70/30 train/test split (as in the PersLay paper);
models are trained for a fixed number of epochs and the final test accuracy is
reported (no model selection on the test set). Results go to
``results/orbit5k.json`` and ``results/orbit5k.md``.
"""

from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from torch_persistence import pad_diagrams
from torch_persistence.data import ORBIT_PARAMETERS, orbit_dataset
from torch_persistence.models import PersistenceImageClassifier, PersLayClassifier, PointNet

ROOT = Path(__file__).resolve().parents[1]


def batches(n: int, bs: int, rng: np.random.Generator, shuffle: bool):
    idx = rng.permutation(n) if shuffle else np.arange(n)
    for i in range(0, n, bs):
        yield idx[i : i + bs]


def make_inputs(kind: str, data: dict, idx: np.ndarray, scale: float, max_points: int):
    if kind.startswith("pointnet"):
        return torch.from_numpy(data["points"][idx])
    out = []
    for key in ("dgm0", "dgm1"):
        dg = [torch.from_numpy(data[key][i]) / scale for i in idx]
        out.append(pad_diagrams(dg, max_points=max_points))
    return out


def run_split(
    kind: str, data: dict, split_seed: int, epochs: int, lr: float, bs: int, max_points: int
) -> dict:
    torch.manual_seed(split_seed)
    rng = np.random.default_rng(split_seed)
    n = len(data["labels"])
    perm = rng.permutation(n)
    n_train = int(0.7 * n)
    tr, te = perm[:n_train], perm[n_train:]
    # scale diagrams by the largest finite death value seen in training data
    scale = float(max(np.max(data[k][i][:, 1], initial=0.0) for k in ("dgm0", "dgm1") for i in tr))
    n_classes = len(ORBIT_PARAMETERS)
    model = {
        "perslay": lambda: PersLayClassifier(n_classes),
        "image": lambda: PersistenceImageClassifier(n_classes),
        "pointnet": lambda: PointNet(n_classes),
        "pointnet-plain": lambda: PointNet(n_classes, periodic=False),
    }[kind]()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    y = torch.from_numpy(data["labels"]).long()
    loss_fn = nn.CrossEntropyLoss()
    t0 = time.time()
    for _ in range(epochs):
        model.train()
        for b in batches(len(tr), bs, rng, True):
            ib = tr[b]
            loss = loss_fn(model(make_inputs(kind, data, ib, scale, max_points)), y[ib])
            opt.zero_grad()
            loss.backward()
            opt.step()
        sched.step()
    model.eval()
    correct = 0
    with torch.no_grad():
        for b in batches(len(te), 256, rng, False):
            ib = te[b]
            pred = model(make_inputs(kind, data, ib, scale, max_points)).argmax(1)
            correct += int((pred == y[ib]).sum())
    return {
        "split": split_seed,
        "test_accuracy": correct / len(te),
        "train_seconds": time.time() - t0,
        "parameters": sum(p.numel() for p in model.parameters()),
    }


def markdown_table(results: dict) -> str:
    names = {
        "perslay": "PersLay (H0 + H1 diagrams)",
        "image": "Persistence images + MLP",
        "pointnet": "PointNet, torus embedding (cos, sin)",
        "pointnet-plain": "PointNet, raw (x, y)",
    }
    lines = [
        "| model | input | test accuracy (mean ± std) | parameters | epochs | splits | median train time / split |",
        "|---|---|---|---|---|---|---|",
    ]
    for kind, r in results.items():
        inp = "point cloud" if kind.startswith("pointnet") else "persistence diagrams"
        secs = np.median([x["train_seconds"] for x in r["runs"]])
        lines.append(
            f"| {names[kind]} | {inp} | {100 * r['mean']:.1f} ± {100 * r['std']:.1f} % | "
            f"{r['runs'][0]['parameters']:,} | {r['runs'][0]['epochs']} | {len(r['runs'])} | {secs:.0f} s |"
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="perslay,image,pointnet")
    ap.add_argument("--splits", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--epochs-pointnet", type=int, default=25, help="PointNet is ~20x slower per epoch")
    ap.add_argument("--max-points", type=int, default=400, help="most persistent points kept per diagram")
    ap.add_argument("--n-per-class", type=int, default=1000)
    ap.add_argument("--out", default=str(ROOT / "results" / "orbit5k.json"))
    ap.add_argument("--threads", type=int, default=0, help="torch threads (0: PyTorch default)")
    args = ap.parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)
    t = time.time()
    data = orbit_dataset(args.n_per_class, cache=ROOT / "data" / f"orbit{5 * args.n_per_class}.npz")
    print(f"dataset ready in {time.time() - t:.1f}s: {len(data['labels'])} orbits")
    lrs = {"perslay": 3e-3, "image": 1e-3, "pointnet": 1e-3, "pointnet-plain": 1e-3}
    results = {}
    for kind in args.models.split(","):
        runs = []
        for s in range(args.splits):
            epochs = args.epochs_pointnet if kind.startswith("pointnet") else args.epochs
            r = run_split(kind, data, s, epochs, lrs[kind], 64, args.max_points)
            r["epochs"] = epochs
            runs.append(r)
            print(
                f"{kind:9s} split {s}: acc {r['test_accuracy']:.4f} ({r['train_seconds']:.0f}s)", flush=True
            )
        accs = np.array([r["test_accuracy"] for r in runs])
        results[kind] = {
            "runs": runs,
            "mean": float(accs.mean()),
            "std": float(accs.std(ddof=1)) if len(accs) > 1 else 0.0,
        }
    meta = {
        "epochs": args.epochs,
        "epochs_pointnet": args.epochs_pointnet,
        "splits": args.splits,
        "max_points": args.max_points,
        "n_orbits": int(len(data["labels"])),
        "torch": torch.__version__,
        "python": platform.python_version(),
        "machine": platform.machine(),
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps({"meta": meta, "results": results}, indent=1) + "\n")
    md = markdown_table(results)
    Path(args.out).with_suffix(".md").write_text(md)
    print(md)


if __name__ == "__main__":
    main()
