# mobilenet_v2 on cifar10

Run with seed 3407 for 30 epochs on Tesla T4. Source revision `934be937054fe2035ddb006afd0cb9a3c15bad65`.
Training recipe: imagenet-transfer. Test checkpoint: epoch 26. Validation accuracy at that checkpoint: 95.52%.

| Held-out accuracy | Test examples | Serialized weights |
|---:|---:|---:|
| 94.77% | 10,000 | 8.77 MiB |

| Phase | Elapsed (s) | GPU-only energy (J) | Peak CUDA allocated (MiB) |
|---|---:|---:|---:|
| Train | 1,423.51 | 92,135.66 | 1,905.63 |
| Validation | 83.62 | 4,819.54 | 347.99 |
| Test | 5.61 | 315.88 | 347.99 |

Whole-device energy and physical edge measurements are pending.
Elapsed time includes data loading within the timed phases.
Peak CUDA allocated memory measures PyTorch GPU allocations.

![Training and validation curves](learning-curves.png)

![Runtime, GPU memory and GPU energy by epoch](resources.png)
