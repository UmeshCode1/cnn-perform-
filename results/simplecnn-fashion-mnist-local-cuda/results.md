# simple_cnn on fashion_mnist

Run with seed 3407 for 20 epochs on NVIDIA GeForce RTX 4050 Laptop GPU. Source revision `70068c275566ef57d4018e33c3fe5ea670464571`.
Training recipe: scratch. Test checkpoint: epoch 20. Validation accuracy at that checkpoint: 84.78%.

| Held-out accuracy | Test examples | Serialized weights |
|---:|---:|---:|
| 84.17% | 10,000 | 0.08 MiB |

| Phase | Elapsed (s) | GPU-only energy (J) | Peak CUDA allocated (MiB) |
|---|---:|---:|---:|
| Train | 259.41 | 3,008.29 | 142.75 |
| Validation | 25.77 | 457.07 | 98.83 |
| Test | 2.41 | 29.85 | 98.83 |

Whole-device energy and physical edge measurements are pending.
Elapsed time includes data loading within the timed phases.
Peak CUDA allocated memory measures PyTorch GPU allocations.

![Training and validation curves](learning-curves.png)

![Runtime, GPU memory and GPU energy by epoch](resources.png)
