# resnet18 on fashion_mnist

Run with seed 3407 for 20 epochs on NVIDIA GeForce RTX 4050 Laptop GPU. Source revision `ba3d6f497ee29b07d9712bf3b9264321c92079f2`.
Training recipe: scratch. Test checkpoint: epoch 20. Validation accuracy at that checkpoint: 92.07%.

| Held-out accuracy | Test examples | Serialized weights |
|---:|---:|---:|
| 91.61% | 10,000 | 42.73 MiB |

| Phase | Elapsed (s) | GPU-only energy (J) | Peak CUDA allocated (MiB) |
|---|---:|---:|---:|
| Train | 755.10 | 8,585.61 | 292.90 |
| Validation | 64.09 | 768.88 | 256.19 |
| Test | 4.88 | 40.81 | 256.19 |

Whole-device energy and physical edge measurements are pending.
Elapsed time includes data loading within the timed phases.
Peak CUDA allocated memory measures PyTorch GPU allocations.

![Training and validation curves](learning-curves.png)

![Runtime, GPU memory and GPU energy by epoch](resources.png)
