# mobilenet_v2 on fashion_mnist

Run with seed 3407 for 20 epochs on NVIDIA GeForce RTX 4050 Laptop GPU. Source revision `e5c3a5b249c5d182f455c0f07cdcdd13b2a2d6b0`.
Training recipe: scratch. Test checkpoint: epoch 20. Validation accuracy at that checkpoint: 91.65%.

| Held-out accuracy | Test examples | Serialized weights |
|---:|---:|---:|
| 90.82% | 10,000 | 8.77 MiB |

| Phase | Elapsed (s) | GPU-only energy (J) | Peak CUDA allocated (MiB) |
|---|---:|---:|---:|
| Train | 564.65 | 9,585.97 | 293.56 |
| Validation | 37.43 | 676.05 | 126.93 |
| Test | 3.00 | 38.88 | 126.93 |

Whole-device energy and physical edge measurements are pending.
Elapsed time includes data loading within the timed phases.
Peak CUDA allocated memory measures PyTorch GPU allocations.

![Training and validation curves](learning-curves.png)

![Runtime, GPU memory and GPU energy by epoch](resources.png)
