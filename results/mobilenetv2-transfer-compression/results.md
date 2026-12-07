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
| cuda | none | 0% | fp32 | 94.77% | 8.77 | 4.587 |
| cuda | none | 0% | fp16 | 94.75% | 4.43 | 5.294 |
| cuda | structured | 10% | fp32 | 23.87% | 8.06 | 4.715 |
| cuda | structured | 10% | fp16 | 23.95% | 4.08 | 5.049 |
| cuda | structured | 20% | fp32 | 10.63% | 7.36 | 4.890 |
| cuda | structured | 20% | fp16 | 10.62% | 3.73 | 5.055 |
| cuda | structured | 30% | fp32 | 10.09% | 6.66 | 4.549 |
| cuda | structured | 30% | fp16 | 10.10% | 3.38 | 7.196 |
| cuda | structured | 40% | fp32 | 10.00% | 5.96 | 5.814 |
| cuda | structured | 40% | fp16 | 10.00% | 3.03 | 6.265 |
| cuda | structured | 50% | fp32 | 11.13% | 5.26 | 5.554 |
| cuda | structured | 50% | fp16 | 11.11% | 2.68 | 7.736 |
| cuda | unstructured | 10% | fp32 | 94.70% | 8.77 | 5.877 |
| cuda | unstructured | 10% | fp16 | 94.69% | 4.43 | 6.789 |
| cuda | unstructured | 20% | fp32 | 94.40% | 8.77 | 5.700 |
| cuda | unstructured | 20% | fp16 | 94.41% | 4.43 | 6.517 |
| cuda | unstructured | 30% | fp32 | 93.80% | 8.77 | 6.387 |
| cuda | unstructured | 30% | fp16 | 93.79% | 4.43 | 6.890 |
| cuda | unstructured | 40% | fp32 | 92.29% | 8.77 | 5.594 |
| cuda | unstructured | 40% | fp16 | 92.27% | 4.43 | 7.815 |
| cpu | guided | 35% | mixed_int8 | 13.13% | 2.49 | 6.555 |

The 90% line is a reporting reference. CPU timing was collected locally. CUDA timing uses the local NVIDIA RTX 4050 Laptop GPU. The official test evaluation used batch size 128 on CPU and 16 on GPU. Both timed inference paths used batch size 1. Whole-device power and physical edge deployment were not measured.

![Test accuracy by pruning fraction](accuracy.png)

![Accuracy and stored size](accuracy-size.png)

![Latency and test accuracy](latency-accuracy.png)
## Verified observations

Dense FP16 retained 94.75% test accuracy. Unstructured pruning at 40% with FP16 retained 92.27%. Static INT8 with 20% unstructured pruning retained 92.01%; dense INT8 reached 92.11% at the same stored size. Zero-valued weights use dense storage in these exports. INT4 was unsupported on the available backend.
