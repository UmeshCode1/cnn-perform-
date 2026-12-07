# Ten-optimizer MobileNetV2 CIFAR-10 screening study

The search used 18 measured candidates from the same checkpoint and validation split. Each optimizer received five seeds and 660 catalogue lookups per seed. Repeated lookups reuse the same measurement. The 660-evaluation budget is a separate screening protocol.

| Algorithm | Mean winner score (lower is better) | Best winner score |
|---|---:|---:|
| ALO | 0.45633 | 0.45633 |
| WOA | 0.45633 | 0.45633 |
| MGO | 0.45633 | 0.45633 |
| GOA | 0.45633 | 0.45633 |
| GWO | 0.45633 | 0.45633 |
| GMO | 0.45633 | 0.45633 |
| MVO | 0.45864 | 0.45633 |
| MFO | 0.45633 | 0.45633 |
| SCA | 0.45633 | 0.45633 |
| AOA | 0.45633 | 0.45633 |

The exact Pareto archive was computed across the full measured catalogue. The chart projects three objectives onto two axes, with marker size reflecting model bytes. This small zero-shot grid uses validation accuracy and omits energy. It provides a pipeline check, with no held-out test claims or general optimizer rankings.

![Convergence](convergence.png)

![Pareto archive](pareto.png)
