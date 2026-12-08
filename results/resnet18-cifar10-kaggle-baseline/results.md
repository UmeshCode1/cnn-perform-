# resnet18 on cifar10

Run with seed 3407 for 20 epochs on Tesla T4. Source revision `e1a21b3ccb4c4e6b8955d4635f7f64e100ff5aa5`.
Training recipe: scratch. Test checkpoint: epoch 20. Validation accuracy at that checkpoint: 74.16%.

| Held-out accuracy | Test examples | Serialized weights |
|---:|---:|---:|
| 74.17% | 10,000 | 42.73 MiB |

| Phase | Elapsed (s) | GPU-only energy (J) | Peak CUDA allocated (MiB) |
|---|---:|---:|---:|
| Train | 316.57 | 20,266.76 | 323.09 |
| Validation | 27.94 | 1,461.51 | 295.31 |
| Test | 2.83 | 112.83 | 295.31 |

Whole-device energy and physical edge measurements are pending.
Elapsed time includes data loading within the timed phases.
Peak CUDA allocated memory measures PyTorch GPU allocations.

![Training and validation curves](learning-curves.png)

![Runtime, GPU memory and GPU energy by epoch](resources.png)
