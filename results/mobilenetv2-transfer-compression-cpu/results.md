# Compression of the 94.77% MobileNetV2 transfer checkpoint

All variants use the same frozen parent, 96-pixel input preprocessing and the full official CIFAR-10 test set.
The fixed grid uses zero-shot pruning and post-training quantization. The guided variant, when available, uses validation-ranked blocks and training-only calibration.

Parent weights SHA-256: `676f2202519967f673d403495383274419367eee17cfe934546e364cf62ad495`.

| Device | Method | Target | Precision | Test accuracy | Weights (MiB) | Batch-1 median (ms) |
|---|---|---:|---|---:|---:|---:|
| cpu | none | 0% | fp32 | 94.77% | 8.76 | 12.742 |
| cpu | none | 0% | int8 | 92.11% | 2.53 | 7.109 |
| cpu | structured | 10% | fp32 | 23.89% | 8.06 | 9.861 |
| cpu | structured | 10% | int8 | 22.08% | 2.33 | 7.420 |
| cpu | structured | 20% | fp32 | 10.63% | 7.36 | 8.655 |
| cpu | structured | 20% | int8 | 10.39% | 2.13 | 7.745 |
| cpu | structured | 30% | fp32 | 10.11% | 6.66 | 7.082 |
| cpu | structured | 30% | int8 | 10.57% | 1.93 | 7.881 |
| cpu | structured | 40% | fp32 | 10.00% | 5.96 | 6.975 |
| cpu | structured | 40% | int8 | 10.00% | 1.74 | 8.152 |
| cpu | structured | 50% | fp32 | 11.16% | 5.26 | 5.400 |
| cpu | structured | 50% | int8 | 11.57% | 1.54 | 6.677 |
| cpu | unstructured | 10% | fp32 | 94.71% | 8.76 | 7.335 |
| cpu | unstructured | 10% | int8 | 91.91% | 2.53 | 7.249 |
| cpu | unstructured | 20% | fp32 | 94.41% | 8.76 | 7.681 |
| cpu | unstructured | 20% | int8 | 92.01% | 2.53 | 14.132 |
| cpu | unstructured | 30% | fp32 | 93.78% | 8.76 | 9.567 |
| cpu | unstructured | 30% | int8 | 91.77% | 2.53 | 9.598 |
| cpu | unstructured | 40% | fp32 | 92.29% | 8.76 | 9.405 |
| cpu | unstructured | 40% | int8 | 89.85% | 2.53 | 8.249 |
| cpu | guided | 35% | mixed_int8 | 13.13% | 2.49 | 6.555 |

The 90% line is a reporting reference. Cross-device latency is reported separately. Whole-device power and physical edge deployment were not measured.

![Test accuracy by pruning fraction](accuracy.png)

![Accuracy and stored size](accuracy-size.png)

![Latency and test accuracy](latency-accuracy.png)
