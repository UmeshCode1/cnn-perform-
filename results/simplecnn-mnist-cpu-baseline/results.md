# simple_cnn on mnist

Run with seed 3407 for 20 epochs on cpu. Source revision `3d4daf9a4f7a3e41692b6362c8e1107dbdcf8315`.
Training recipe: scratch. Test checkpoint: epoch 20. Validation accuracy at that checkpoint: 88.43%.

| Held-out accuracy | Test examples | Serialized weights |
|---:|---:|---:|
| 88.31% | 10,000 | 0.08 MiB |

| Phase | Elapsed (s) | GPU-only energy (J) | Peak CUDA allocated (MiB) |
|---|---:|---:|---:|
| Train | 813.37 | Unavailable | Unavailable |
| Validation | 51.68 | Unavailable | Unavailable |
| Test | 4.66 | Unavailable | Unavailable |

Whole-device energy and physical edge measurements are pending.
Elapsed time includes data loading within the timed phases.
Peak CUDA allocated memory measures PyTorch GPU allocations.

![Training and validation curves](learning-curves.png)

![Runtime, GPU memory and GPU energy by epoch](resources.png)

## CPU inference profiling

Batch size 1, 4 PyTorch threads, 20 warm-ups and 100 timed calls. Inputs were prepared before timing.

| Median latency (ms) | p95 latency (ms) | Throughput (images/s) |
|---:|---:|---:|
| 0.343 | 1.265 | 1934.40 |

![CPU inference latency distribution](cpu-latency.png)

## Held-out error analysis

The archived checkpoint reproduced 8,831 correct predictions. See [raw confusion counts](confusion-matrix.csv).

![Row-normalized confusion matrix](confusion-matrix.png)
