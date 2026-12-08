# Compression of the 94.77% MobileNetV2 transfer checkpoint

All variants use the same frozen parent, 96-pixel input preprocessing and the full official CIFAR-10 test set.
The fixed grid uses zero-shot pruning and post-training quantization. The guided variant, when available, uses validation-ranked blocks and training-only calibration.

Parent weights SHA-256: `676f2202519967f673d403495383274419367eee17cfe934546e364cf62ad495`.

| Device | Method | Target | Precision | Test accuracy | Weights (MiB) | Batch-1 median (ms) |
|---|---|---:|---|---:|---:|---:|
| cuda | none | 0% | fp32 | 94.77% | 8.77 | 4.510 |
| cuda | none | 0% | fp16 | 94.74% | 4.43 | 5.486 |
| cuda | structured | 10% | fp32 | 23.89% | 8.06 | 4.673 |
| cuda | structured | 10% | fp16 | 23.96% | 4.08 | 5.458 |
| cuda | structured | 20% | fp32 | 10.63% | 7.36 | 4.535 |
| cuda | structured | 20% | fp16 | 10.63% | 3.73 | 5.755 |
| cuda | structured | 30% | fp32 | 10.11% | 6.66 | 4.722 |
| cuda | structured | 30% | fp16 | 10.11% | 3.38 | 5.420 |
| cuda | structured | 40% | fp32 | 10.00% | 5.96 | 4.729 |
| cuda | structured | 40% | fp16 | 10.00% | 3.03 | 5.503 |
| cuda | structured | 50% | fp32 | 11.16% | 5.26 | 4.624 |
| cuda | structured | 50% | fp16 | 11.12% | 2.68 | 5.733 |
| cuda | unstructured | 10% | fp32 | 94.71% | 8.77 | 4.786 |
| cuda | unstructured | 10% | fp16 | 94.70% | 4.43 | 5.818 |
| cuda | unstructured | 20% | fp32 | 94.41% | 8.77 | 4.698 |
| cuda | unstructured | 20% | fp16 | 94.40% | 4.43 | 5.737 |
| cuda | unstructured | 30% | fp32 | 93.78% | 8.77 | 4.607 |
| cuda | unstructured | 30% | fp16 | 93.81% | 4.43 | 5.472 |
| cuda | unstructured | 40% | fp32 | 92.29% | 8.77 | 4.670 |
| cuda | unstructured | 40% | fp16 | 92.27% | 4.43 | 5.506 |

The 90% line is a reporting reference. These runs used a Kaggle Tesla T4. Compare latency with this device, not with the separate RTX 4050 experiments. Whole-device power and physical edge deployment were not measured.

![Test accuracy by pruning fraction](accuracy.png)

![Accuracy and stored size](accuracy-size.png)

![Latency and test accuracy](latency-accuracy.png)
