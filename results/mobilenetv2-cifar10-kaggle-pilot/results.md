# mobilenet_v2 on cifar10

Run with seed 3407 for 20 epochs on Tesla T4. Source revision `913ac4fa36b5cfe0580eb3c7151881b14a3cfdea`.

| Held-out accuracy | Test examples | Serialized weights |
|---:|---:|---:|
| 69.89% | 10,000 | 8.77 MiB |

| Phase | Elapsed (s) | GPU-only energy (J) | Peak CUDA allocated (MiB) |
|---|---:|---:|---:|
| Train | 401.78 | 20,561.73 | 312.65 |
| Validation | 29.90 | 1,220.01 | 127.44 |
| Test | 3.11 | 109.25 | 127.44 |

Whole-device energy and physical edge measurements are pending.
Elapsed time includes data loading within the timed phases.
Peak CUDA allocated memory measures PyTorch GPU allocations.

![Training and validation curves](learning-curves.png)

![Runtime, GPU memory and GPU energy by epoch](resources.png)
