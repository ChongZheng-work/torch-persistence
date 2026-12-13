| model | input | test accuracy (mean ± std) | parameters | epochs | splits | median train time / split |
|---|---|---|---|---|---|---|
| PersLay (H0 + H1 diagrams) | persistence diagrams | 89.3 ± 0.9 % | 68,295 | 60 | 5 | 176 s |
| Persistence images + MLP | persistence diagrams | 90.3 ± 0.9 % | 121,797 | 60 | 5 | 34 s |
| PointNet, torus embedding (cos, sin) | point cloud | 99.3 ± 0.2 % | 76,357 | 25 | 5 | 417 s |
| PointNet, raw (x, y) | point cloud | 98.6 ± 0.3 % | 76,229 | 25 | 3 | 902 s |
