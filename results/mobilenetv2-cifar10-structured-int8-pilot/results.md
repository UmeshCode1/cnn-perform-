# MobileNetV2 CIFAR-10 structured pruning and static INT8 pilot

Verified checkpoint from the [Kaggle GPU baseline](../mobilenetv2-cifar10-kaggle-pilot/results.md). The compressed variant used magnitude-ranked expansion channel pruning, one epoch of teacher-guided fine-tuning on CPU, and validation-only static INT8 calibration.

| Configuration | Test accuracy (10,000 images) | Serialized weights (bytes) | Median CPU latency (ms) |
|---|---:|---:|---:|
| Dense FP32 parent | 69.89% | 9,190,859 | Pending matched control |
| Structured pruning + fine-tuning + static INT8 | 70.41% | 2,234,007 | 6.074 |

Pruning removed 19.99% of eligible expansion channels. The final model used 2,048 validation examples for calibration. Batch-1 inference used 20 warm-ups and 100 timed CPU calls. The observed p95 latency was 7.619 ms. GPU energy, whole-device energy and physical-edge performance are unavailable for this run.

The comparison combines pruning, teacher-guided fine-tuning and precision conversion. Independent ablations and seeded replications are required to attribute effects.

![Measured CPU latency distribution](latency.png)
