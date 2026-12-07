# mobilenet_v2 on cifar10

Run with seed 3407 for 1 epochs on cpu. Source revision `64b44f682b7adf1d22465393ce1ad061e156bbb5`.

| Held-out accuracy | Test examples | Serialized weights |
|---:|---:|---:|
| 39.63% | 10,000 | 8.76 MiB |

| Phase | Elapsed (s) | GPU-only energy (J) | Peak CUDA allocated (MiB) |
|---|---:|---:|---:|
| Train | 133.48 | Unavailable | Unavailable |
| Validation | 2.23 | Unavailable | Unavailable |
| Test | 4.12 | Unavailable | Unavailable |

Whole-device energy and physical edge measurements are pending.
Elapsed time includes data loading within the timed phases.
Peak CUDA allocated memory measures PyTorch GPU allocations.

![Training and validation curves](learning-curves.png)

![Runtime, GPU memory and GPU energy by epoch](resources.png)

## CPU inference profiling

Batch size 1, 4 PyTorch threads, 20 warm-ups and 100 timed calls. Inputs were prepared before timing.

| Median latency (ms) | p95 latency (ms) | Throughput (images/s) |
|---:|---:|---:|
| 4.818 | 5.776 | 208.26 |

![CPU inference latency distribution](cpu-latency.png)
