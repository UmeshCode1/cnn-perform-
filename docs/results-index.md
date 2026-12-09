# Research data index

Verified snapshot for 8 December 2026. Results keep their original dataset, training track, precision, and device labels.

The master tables cover 48 dense baseline cells and 192 compression cells. 48 dense baselines and 192 compression variants have measurements. The 480-combination optimizer benchmark is a separate experiment manifest.

| Evidence | What is included |
|---|---|
| [Master CSV](../results/verified-five-tables/all-datasets-five-tables.csv) | 240 scratch-track protocol rows across eight datasets. 240 measured and 0 pending. |
| [Master Excel workbook](../results/verified-five-tables/verified-results-240-measured.xlsx), [PDF](../results/verified-five-tables/verified-five-tables.pdf), [executed notebook](../notebooks/verified-five-tables.ipynb) | The same coverage with dataset tables and the workbook's accuracy and size charts. |
| [Figure plates PDF](../results/verified-five-table-figures/figures.pdf) | Four pages covering protocol coverage, held-out accuracy and weight size, validation learning curves, and MNIST MobileNetV2 pruning sensitivity. |
| [ResNet-18 CIFAR-10](../results/resnet18-cifar10-kaggle-baseline) | Completed 20-epoch scratch run, 74.17% official test accuracy, raw metrics, learning curves, GPU telemetry, split indices and logs. |
| [MobileNetV2 transfer learning](../results/mobilenetv2-cifar10-transfer) | 94.77% official test accuracy, 30 epochs, learning curves, configuration, exact splits and logs. |
| [Transfer compression on CPU and RTX 4050](../results/mobilenetv2-transfer-compression) | 41 measured variants and 4,100 raw inference calls, plus layer sensitivity and the INT4 support check. |
| [Transfer compression on Kaggle T4](../results/mobilenetv2-transfer-compression-kaggle-t4) | 20 additional measured variants and 2,000 raw inference calls. Dense FP16 achieved 94.74%. |
| [Optimizer screening](../results/mobilenetv2-ten-optimizer-screening) | 18 measured candidates, 50 seeded searches, 33,000 recorded lookups, convergence and Pareto graphs. |
| [MNIST baseline](../results/simplecnn-mnist-cpu-baseline) | 88.31% official test accuracy, training curves, raw data and the held-out confusion matrix. |

48 of 48 dense baseline rows have evidence in the original scratch protocol. Table 2 has 48 measured rows; Table 3 has 48 measured rows; Table 4 has 48 measured rows; Table 5 has 48 measured rows. The transfer and hardware studies have their own result bundles.

Original training checkpoints are available in the corresponding [ResNet-18 Kaggle output](https://www.kaggle.com/code/ummeshpatel/cnn-resnet18-cifar10-20ep/output), [MobileNetV2 scratch output](https://www.kaggle.com/code/ummeshpatel/cnn-cifar10-pilot-913ac4f/output), and [transfer output](https://www.kaggle.com/code/ummeshpatel/cnn-mobilenetv2-cifar10-transfer/output). The [Kaggle compression output](https://www.kaggle.com/code/ummeshpatel/cnn-transfer-compression-fp16/output) retains the T4 variants. Each published result bundle includes a checksum manifest.

## Scratch protocol queue and latest measurements

Table 2-5 compression tests completed for the verified ResNet-18/CIFAR-10 and SimpleCNN/MNIST parents. The table contains 240 verified and 0 pending rows. The 35% guided mixed-INT8 ResNet-18 run achieved 73.07% test accuracy with 7.06 MiB of serialized weights. The 35% SimpleCNN run achieved 39.36%. Both evaluated the full official test split.

The local baseline sweep encountered Windows paging errors. The dataset packages now use Kaggle's free GPU workers. Kaggle permits two concurrent batch sessions on this account. The dispatcher submits the queued dataset packages as slots become available. Completed baselines require independent verification and provide the parents for remaining compression runs. Other architecture-specific adapters still require validation before their compression rows can be executed.

Five additional scratch baselines were verified from Kaggle artifacts. CIFAR-10 ShuffleNetV2 achieved 63.46%. On MNIST, MobileNetV2 reached 99.06%, ResNet-18 99.09%, ShuffleNetV2 98.79%, and EfficientNet-B0 96.89%. Each covers 10,000 official test examples. The VGG-16 MNIST run stopped during CUDA backpropagation and has no measured result.

The VGG-16 retry uses the same 20-epoch scratch protocol and the deterministic pooling fix. The training notebook supports a Colab GPU runtime and writes raw artifacts and plots after execution. [GitHub training notebook](../notebooks/vgg16-mnist-training.ipynb) · [Open in Colab](https://colab.research.google.com/github/UmeshCode1/cnn-perform-/blob/main/notebooks/vgg16-mnist-training.ipynb)

## MNIST compression results

These CPU runs used the verified scratch checkpoints and all 10,000 official MNIST test examples. The parent and compression measurements are single runs. The compressed variants received zero fine-tuning epochs.

| Protocol | ResNet-18 test accuracy | MobileNetV2 test accuracy |
|---|---:|---:|
| Dense FP32 baseline | 99.09% | 99.06% |
| 30% structured FP32 | 98.46% | 45.07% |
| 30% structured static INT8 | 98.44% | 44.54% |
| 50% structured static INT8 | 96.41% | 10.52% |
| 35% sensitivity-guided mixed INT8 | 97.67% | 94.38% |

ResNet-18 at 30% structured pruning and static INT8 has 7.63 MiB of serialized weights, down from 42.73 MiB for the dense checkpoint. [Per-run JSON and checksums](../results/verified-five-tables) · [MobileNetV2 layer sensitivity and matched validation ablation](../results/mnist-mobilenetv2-layer-results)

## Figures and source data

| Figure | Source |
|---|---|
| [Coverage heatmap](../results/verified-five-table-figures/coverage.png) and [accuracy and size](../results/verified-five-table-figures/accuracy-and-weights.png) | [Five-table CSV](../results/verified-five-tables/all-datasets-five-tables.csv) |
| [Validation learning curves](../results/verified-five-table-figures/validation-curves.png) | [Per-epoch metrics CSVs](../results/verified-five-tables) |
| [MNIST layer sensitivity](../results/verified-five-table-figures/mnist-layer-sensitivity.png) | [Pruning probes CSV](../results/mnist-mobilenetv2-layer-results/layers.csv) |
| [Optimizer convergence](../results/mobilenetv2-ten-optimizer-screening/convergence.png) and [Pareto trade-offs](../results/mobilenetv2-ten-optimizer-screening/pareto.png) | [MobileNetV2 screening runs](../results/mobilenetv2-ten-optimizer-screening) |
| [T4 inference latency and accuracy](../results/mobilenetv2-transfer-compression-kaggle-t4/latency-accuracy.png) and [training resources](../results/mobilenetv2-cifar10-kaggle-pilot/resources.png) | [Transfer compression evidence](../results/mobilenetv2-transfer-compression-kaggle-t4) and [scratch GPU telemetry](../results/mobilenetv2-cifar10-kaggle-pilot) |

## Fashion-MNIST SimpleCNN

The 20-epoch scratch baseline ran on a local RTX 4050. The four compression variants ran on CPU with zero fine-tuning epochs. Every row used the full 10,000-example Fashion-MNIST test split.

| Protocol | Test accuracy | Serialized weights (MiB) |
|---|---:|---:|
| T1 Dense baseline | 84.17% | 0.083 |
| T2 Structured channel pruning | 13.61% | 0.044 |
| T3 Structured pruning + quantization | 14.27% | 0.018 |
| T4 High compression + quantization | 17.03% | 0.013 |
| T5 Sensitivity-guided mixed precision | 12.30% | 0.018 |

[Baseline checkpoint, raw metrics and GPU-only measurements](../results/simplecnn-fashion-mnist-local-cuda) · [Compressed weights and raw results](../results/simplecnn-fashion-mnist-local-cuda/compression)

## Additional measured protocols

| Dataset | Model | Protocol | Test accuracy | Serialized weights (MiB) |
|---|---|---|---:|---:|
| CIFAR-10 | ShuffleNetV2 | T1 Dense baseline | 63.46% | 4.986 |
| CIFAR-10 | ShuffleNetV2 | T2 Structured channel pruning | 29.06% | 4.171 |
| CIFAR-10 | ShuffleNetV2 | T3 Structured pruning + quantization | 28.84% | 1.232 |
| CIFAR-10 | ShuffleNetV2 | T4 High compression + quantization | 15.43% | 1.084 |
| CIFAR-10 | ShuffleNetV2 | T5 Sensitivity-guided mixed precision | 51.92% | 1.301 |
| MNIST | ShuffleNetV2 | T1 Dense baseline | 98.79% | 4.986 |
| MNIST | EfficientNet-B0 | T1 Dense baseline | 96.89% | 15.621 |
| MNIST | ShuffleNetV2 | T2 Structured channel pruning | 91.34% | 4.171 |
| MNIST | EfficientNet-B0 | T2 Structured channel pruning | 77.35% | 11.459 |
| MNIST | ShuffleNetV2 | T3 Structured pruning + quantization | 91.14% | 1.232 |
| MNIST | EfficientNet-B0 | T3 Structured pruning + quantization | 76.41% | 3.387 |
| MNIST | ShuffleNetV2 | T4 High compression + quantization | 52.65% | 1.084 |
| MNIST | EfficientNet-B0 | T4 High compression + quantization | 32.68% | 2.614 |
| MNIST | ShuffleNetV2 | T5 Sensitivity-guided mixed precision | 97.93% | 1.301 |
| MNIST | EfficientNet-B0 | T5 Sensitivity-guided mixed precision | 97.35% | 3.227 |
| Fashion-MNIST | ResNet-18 | T1 Dense baseline | 91.61% | 42.730 |
| Fashion-MNIST | ResNet-18 | T2 Structured channel pruning | 88.77% | 30.124 |
| Fashion-MNIST | ResNet-18 | T3 Structured pruning + quantization | 88.83% | 7.627 |
| Fashion-MNIST | ResNet-18 | T4 High compression + quantization | 45.45% | 5.531 |
| Fashion-MNIST | ResNet-18 | T5 Sensitivity-guided mixed precision | 91.44% | 6.618 |

ShuffleNetV2 structured pruning narrows the hidden channels in branch 2 while keeping both branch output widths fixed. EfficientNet-B0 pruning narrows expanded MBConv channels and the corresponding squeeze-excitation gate dimensions. [Source results and per-run checksums](../results/verified-five-tables)

[ResNet-18 Fashion-MNIST training curves, GPU-only energy, and raw per-epoch metrics](../results/resnet18-fashion-mnist-local-cuda/results.md)

## Fashion-MNIST MobileNetV2

| Protocol | Test accuracy | Serialized weights (MiB) |
|---|---:|---:|
| T1 Dense baseline | 90.82% | 8.765 |
| T2 Structured channel pruning | 35.29% | 6.657 |
| T3 Structured pruning + quantization | 35.22% | 1.933 |
| T4 High compression + quantization | 12.02% | 1.543 |
| T5 Sensitivity-guided mixed precision | 89.72% | 1.789 |

The dense model trained for 20 epochs on the RTX 4050. The compressed variants ran on CPU without fine-tuning. Each was evaluated on the full official 10,000-image test split. [Training curves, GPU-only energy and per-epoch metrics](../results/mobilenetv2-fashion-mnist-local-cuda/results.md) · [Per-run compression data](../results/verified-five-tables)

[Layer sensitivity and matched pruning measurements](../results/fashion-mobilenetv2-layer-results)

## EuroSAT SimpleCNN

The Kaggle CPU campaign evaluated all five protocols on the same deterministic stratified held-out split of 5,400 examples. Compression ran without fine-tuning.

| Protocol | Held-out test accuracy |
|---|---:|
| T1 Dense baseline | 76.43% |
| T2 Structured channel pruning | 28.57% |
| T3 Structured pruning + quantization | 30.11% |
| T4 High compression + quantization | 20.43% |
| T5 Sensitivity-guided mixed precision | 41.20% |

[Kaggle run](https://www.kaggle.com/code/ummeshpatel/cnn-eurosat-simplecnn-cpu) · [Per-run records](../results/verified-five-tables)

## BloodMNIST and SVHN SimpleCNN

| Dataset | Protocol | Held-out test accuracy | Test examples |
|---|---|---:|---:|
| SVHN | T1 Dense baseline | 51.52% | 26,032 |
| SVHN | T2 Structured channel pruning | 10.56% | 26,032 |
| SVHN | T3 Structured pruning + quantization | 10.93% | 26,032 |
| SVHN | T4 High compression + quantization | 7.80% | 26,032 |
| SVHN | T5 Sensitivity-guided mixed precision | 17.01% | 26,032 |
| BloodMNIST | T1 Dense baseline | 75.97% | 3,421 |
| BloodMNIST | T2 Structured channel pruning | 9.35% | 3,421 |
| BloodMNIST | T3 Structured pruning + quantization | 9.15% | 3,421 |
| BloodMNIST | T4 High compression + quantization | 16.92% | 3,421 |
| BloodMNIST | T5 Sensitivity-guided mixed precision | 13.56% | 3,421 |

Both campaigns ran on Kaggle CPU. Compressed variants used zero fine-tuning epochs. [BloodMNIST Kaggle run](https://www.kaggle.com/code/ummeshpatel/cnn-bloodmnist-simplecnn-cpu) · [SVHN Kaggle run](https://www.kaggle.com/code/ummeshpatel/cnn-svhn-simplecnn-cpu)

## EuroSAT and BloodMNIST follow-up

| Dataset | Architecture | Protocol | Test accuracy | Test examples |
|---|---|---|---:|---:|
| EuroSAT | MobileNetV2 | T1 Dense baseline | 79.80% | 5,400 |
| EuroSAT | ShuffleNetV2 | T1 Dense baseline | 73.98% | 5,400 |
| EuroSAT | MobileNetV2 | T2 Structured channel pruning | 23.30% | 5,400 |
| EuroSAT | ShuffleNetV2 | T2 Structured channel pruning | 21.30% | 5,400 |
| EuroSAT | MobileNetV2 | T3 Structured pruning + quantization | 22.70% | 5,400 |
| EuroSAT | ShuffleNetV2 | T3 Structured pruning + quantization | 21.09% | 5,400 |
| EuroSAT | MobileNetV2 | T4 High compression + quantization | 9.24% | 5,400 |
| EuroSAT | ShuffleNetV2 | T4 High compression + quantization | 12.33% | 5,400 |
| EuroSAT | MobileNetV2 | T5 Sensitivity-guided mixed precision | 66.83% | 5,400 |
| EuroSAT | ShuffleNetV2 | T5 Sensitivity-guided mixed precision | 40.28% | 5,400 |
| BloodMNIST | MobileNetV2 | T1 Dense baseline | 86.09% | 3,421 |
| BloodMNIST | MobileNetV2 | T2 Structured channel pruning | 34.58% | 3,421 |
| BloodMNIST | MobileNetV2 | T3 Structured pruning + quantization | 33.97% | 3,421 |
| BloodMNIST | MobileNetV2 | T4 High compression + quantization | 18.24% | 3,421 |
| BloodMNIST | MobileNetV2 | T5 Sensitivity-guided mixed precision | 24.99% | 3,421 |

EuroSAT MobileNetV2 trained on the local RTX 4050. The other two baselines ran on Kaggle CPU. Compressed variants ran on CPU without fine-tuning. [Per-run records](../results/verified-five-tables)

## STL-10 SimpleCNN

The baseline and four compressed variants ran on Kaggle CPU. Every evaluation used the full 8,000-image official test split. No fine-tuning was used.

| Protocol | Test accuracy |
|---|---:|
| T1 Dense baseline | 46.35% |
| T2 Structured channel pruning | 25.65% |
| T3 Structured pruning + quantization | 25.59% |
| T4 High compression + quantization | 18.93% |
| T5 Sensitivity-guided mixed precision | 21.54% |

[Kaggle run](https://www.kaggle.com/code/ummeshpatel/cnn-stl10-simplecnn-cpu) · [Per-run evidence](../results/verified-five-tables)

The completed CIFAR-10 batch added two dense baseline results on the 10,000-image official test split. SimpleCNN 60.27%, EfficientNet-B0 42.13%. [Kaggle batch](https://www.kaggle.com/code/ummeshpatel/cnn-master-cifar10) · [Compression follow-up](https://www.kaggle.com/code/ummeshpatel/cnn-cifar10-compression-handoff)

## EuroSAT ResNet-18

The scratch baseline trained on the local RTX 4050. All five protocols used the same 5,400-image held-out split. The compressed versions ran on CPU without fine-tuning.

| Protocol | Held-out accuracy |
|---|---:|
| T1 Dense baseline | 83.76% |
| T2 Structured channel pruning | 55.26% |
| T3 Structured pruning + quantization | 54.89% |
| T4 High compression + quantization | 28.39% |
| T5 Sensitivity-guided mixed precision | 78.80% |

[Per-run evidence](../results/verified-five-tables)

## Results added in the 108-measurement release

| Dataset | Architecture | Protocol | Test accuracy | Test examples |
|---|---|---|---:|---:|
| Fashion-MNIST | ShuffleNetV2 | T1 Dense baseline | 90.07% | 10,000 |
| Fashion-MNIST | EfficientNet-B0 | T1 Dense baseline | 89.77% | 10,000 |
| Fashion-MNIST | ShuffleNetV2 | T2 Structured channel pruning | 71.30% | 10,000 |
| Fashion-MNIST | ShuffleNetV2 | T3 Structured pruning + quantization | 69.44% | 10,000 |
| Fashion-MNIST | ShuffleNetV2 | T4 High compression + quantization | 35.69% | 10,000 |
| Fashion-MNIST | ShuffleNetV2 | T5 Sensitivity-guided mixed precision | 82.50% | 10,000 |
| EuroSAT | EfficientNet-B0 | T1 Dense baseline | 75.85% | 5,400 |
| EuroSAT | EfficientNet-B0 | T2 Structured channel pruning | 21.17% | 5,400 |
| EuroSAT | EfficientNet-B0 | T3 Structured pruning + quantization | 21.28% | 5,400 |
| EuroSAT | EfficientNet-B0 | T4 High compression + quantization | 11.33% | 5,400 |
| EuroSAT | EfficientNet-B0 | T5 Sensitivity-guided mixed precision | 74.83% | 5,400 |

[Per-run evidence](../results/verified-five-tables)

## Results added in the 126-measurement release

| Dataset | Architecture | Protocol | Test accuracy | Test examples |
|---|---|---|---:|---:|
| CIFAR-10 | SimpleCNN | T2 Structured channel pruning | 21.94% | 10,000 |
| CIFAR-10 | EfficientNet-B0 | T2 Structured channel pruning | 30.12% | 10,000 |
| CIFAR-10 | SimpleCNN | T3 Structured pruning + quantization | 21.81% | 10,000 |
| CIFAR-10 | EfficientNet-B0 | T3 Structured pruning + quantization | 16.62% | 10,000 |
| CIFAR-10 | SimpleCNN | T4 High compression + quantization | 14.08% | 10,000 |
| CIFAR-10 | EfficientNet-B0 | T4 High compression + quantization | 12.95% | 10,000 |
| CIFAR-10 | SimpleCNN | T5 Sensitivity-guided mixed precision | 16.68% | 10,000 |
| CIFAR-10 | EfficientNet-B0 | T5 Sensitivity-guided mixed precision | 34.05% | 10,000 |
| Fashion-MNIST | VGG-16 | T1 Dense baseline | 10.00% | 10,000 |
| Fashion-MNIST | EfficientNet-B0 | T2 Structured channel pruning | 76.27% | 10,000 |
| Fashion-MNIST | EfficientNet-B0 | T3 Structured pruning + quantization | 75.91% | 10,000 |
| Fashion-MNIST | EfficientNet-B0 | T4 High compression + quantization | 18.96% | 10,000 |
| Fashion-MNIST | EfficientNet-B0 | T5 Sensitivity-guided mixed precision | 89.45% | 10,000 |
| BloodMNIST | ResNet-18 | T1 Dense baseline | 77.64% | 3,421 |
| BloodMNIST | ResNet-18 | T2 Structured channel pruning | 72.08% | 3,421 |
| BloodMNIST | ResNet-18 | T3 Structured pruning + quantization | 72.00% | 3,421 |
| BloodMNIST | ResNet-18 | T4 High compression + quantization | 41.33% | 3,421 |
| BloodMNIST | ResNet-18 | T5 Sensitivity-guided mixed precision | 37.56% | 3,421 |

[Per-run evidence](../results/verified-five-tables)

## Results added in the 131-measurement release

| Dataset | Architecture | Protocol | Test accuracy | Test examples |
|---|---|---|---:|---:|
| BloodMNIST | ShuffleNetV2 | T1 Dense baseline | 85.44% | 3,421 |
| BloodMNIST | ShuffleNetV2 | T2 Structured channel pruning | 37.77% | 3,421 |
| BloodMNIST | ShuffleNetV2 | T3 Structured pruning + quantization | 37.85% | 3,421 |
| BloodMNIST | ShuffleNetV2 | T4 High compression + quantization | 28.24% | 3,421 |
| BloodMNIST | ShuffleNetV2 | T5 Sensitivity-guided mixed precision | 67.49% | 3,421 |

[Per-run evidence](../results/verified-five-tables)

## Results added in the 132-measurement release

| Dataset | Architecture | Protocol | Test accuracy | Test examples |
|---|---|---|---:|---:|
| Fashion-MNIST | VGG-16 | T2 Structured channel pruning | 10.00% | 10,000 |

[Per-run evidence](../results/verified-five-tables)

## Results added in the 145-measurement release

| Dataset | Architecture | Protocol | Test accuracy | Test examples |
|---|---|---|---:|---:|
| Fashion-MNIST | VGG-16 | T3 Structured pruning + quantization | 10.00% | 10,000 |
| Fashion-MNIST | VGG-16 | T4 High compression + quantization | 10.00% | 10,000 |
| Fashion-MNIST | VGG-16 | T5 Sensitivity-guided mixed precision | 10.00% | 10,000 |
| STL-10 | MobileNetV2 | T1 Dense baseline | 35.24% | 8,000 |
| STL-10 | MobileNetV2 | T2 Structured channel pruning | 10.56% | 8,000 |
| STL-10 | MobileNetV2 | T3 Structured pruning + quantization | 10.36% | 8,000 |
| STL-10 | MobileNetV2 | T4 High compression + quantization | 10.00% | 8,000 |
| STL-10 | MobileNetV2 | T5 Sensitivity-guided mixed precision | 16.20% | 8,000 |
| BloodMNIST | EfficientNet-B0 | T1 Dense baseline | 83.98% | 3,421 |
| BloodMNIST | EfficientNet-B0 | T2 Structured channel pruning | 18.80% | 3,421 |
| BloodMNIST | EfficientNet-B0 | T3 Structured pruning + quantization | 18.85% | 3,421 |
| BloodMNIST | EfficientNet-B0 | T4 High compression + quantization | 16.92% | 3,421 |
| BloodMNIST | EfficientNet-B0 | T5 Sensitivity-guided mixed precision | 72.00% | 3,421 |

[Per-run evidence](../results/verified-five-tables)

## Results added in the 151-measurement release

| Dataset | Architecture | Protocol | Test accuracy | Test examples |
|---|---|---|---:|---:|
| CIFAR-100 | MobileNetV2 | T1 Dense baseline | 34.07% | 10,000 |
| CIFAR-100 | ResNet-18 | T1 Dense baseline | 42.86% | 10,000 |
| CIFAR-100 | ShuffleNetV2 | T1 Dense baseline | 33.57% | 10,000 |
| CIFAR-100 | SimpleCNN | T1 Dense baseline | 28.74% | 10,000 |
| CIFAR-100 | EfficientNet-B0 | T1 Dense baseline | 33.95% | 10,000 |
| STL-10 | ShuffleNetV2 | T1 Dense baseline | 36.58% | 8,000 |

[Per-run evidence](../results/verified-five-tables)

## Results added in the 160-measurement release

| Dataset | Architecture | Protocol | Test accuracy | Test examples |
|---|---|---|---:|---:|
| STL-10 | ResNet-18 | T1 Dense baseline | 50.22% | 8,000 |
| STL-10 | ResNet-18 | T2 Structured channel pruning | 34.79% | 8,000 |
| STL-10 | ShuffleNetV2 | T2 Structured channel pruning | 15.85% | 8,000 |
| STL-10 | ResNet-18 | T3 Structured pruning + quantization | 34.84% | 8,000 |
| STL-10 | ShuffleNetV2 | T3 Structured pruning + quantization | 16.09% | 8,000 |
| STL-10 | ResNet-18 | T4 High compression + quantization | 18.39% | 8,000 |
| STL-10 | ShuffleNetV2 | T4 High compression + quantization | 10.93% | 8,000 |
| STL-10 | ResNet-18 | T5 Sensitivity-guided mixed precision | 44.14% | 8,000 |
| STL-10 | ShuffleNetV2 | T5 Sensitivity-guided mixed precision | 19.54% | 8,000 |

[Per-run evidence](../results/verified-five-tables)

## Results added in the 180-measurement release

| Dataset | Architecture | Protocol | Test accuracy | Test examples |
|---|---|---|---:|---:|
| CIFAR-100 | MobileNetV2 | T2 Structured channel pruning | 1.06% | 10,000 |
| CIFAR-100 | ResNet-18 | T2 Structured channel pruning | 21.06% | 10,000 |
| CIFAR-100 | ShuffleNetV2 | T2 Structured channel pruning | 3.15% | 10,000 |
| CIFAR-100 | SimpleCNN | T2 Structured channel pruning | 3.52% | 10,000 |
| CIFAR-100 | EfficientNet-B0 | T2 Structured channel pruning | 5.59% | 10,000 |
| CIFAR-100 | MobileNetV2 | T3 Structured pruning + quantization | 1.06% | 10,000 |
| CIFAR-100 | ResNet-18 | T3 Structured pruning + quantization | 21.16% | 10,000 |
| CIFAR-100 | ShuffleNetV2 | T3 Structured pruning + quantization | 3.13% | 10,000 |
| CIFAR-100 | SimpleCNN | T3 Structured pruning + quantization | 3.42% | 10,000 |
| CIFAR-100 | EfficientNet-B0 | T3 Structured pruning + quantization | 5.89% | 10,000 |
| CIFAR-100 | MobileNetV2 | T4 High compression + quantization | 1.00% | 10,000 |
| CIFAR-100 | ResNet-18 | T4 High compression + quantization | 6.55% | 10,000 |
| CIFAR-100 | ShuffleNetV2 | T4 High compression + quantization | 1.07% | 10,000 |
| CIFAR-100 | SimpleCNN | T4 High compression + quantization | 1.97% | 10,000 |
| CIFAR-100 | EfficientNet-B0 | T4 High compression + quantization | 2.10% | 10,000 |
| CIFAR-100 | MobileNetV2 | T5 Sensitivity-guided mixed precision | 15.13% | 10,000 |
| CIFAR-100 | ResNet-18 | T5 Sensitivity-guided mixed precision | 19.01% | 10,000 |
| CIFAR-100 | ShuffleNetV2 | T5 Sensitivity-guided mixed precision | 5.50% | 10,000 |
| CIFAR-100 | SimpleCNN | T5 Sensitivity-guided mixed precision | 6.42% | 10,000 |
| CIFAR-100 | EfficientNet-B0 | T5 Sensitivity-guided mixed precision | 29.01% | 10,000 |

[Per-run evidence](../results/verified-five-tables)

## Results added in the 185-measurement release

| Dataset | Architecture | Protocol | Test accuracy | Test examples |
|---|---|---|---:|---:|
| BloodMNIST | VGG-16 | T1 Dense baseline | 19.47% | 3,421 |
| BloodMNIST | VGG-16 | T2 Structured channel pruning | 19.47% | 3,421 |
| BloodMNIST | VGG-16 | T3 Structured pruning + quantization | 19.47% | 3,421 |
| BloodMNIST | VGG-16 | T4 High compression + quantization | 19.47% | 3,421 |
| BloodMNIST | VGG-16 | T5 Sensitivity-guided mixed precision | 19.47% | 3,421 |

[Per-run evidence](../results/verified-five-tables)

## Results added in the 192-measurement release

| Dataset | Architecture | Protocol | Test accuracy | Test examples |
|---|---|---|---:|---:|
| SVHN | EfficientNet-B0 | T1 Dense baseline | 89.41% | 26,032 |
| STL-10 | VGG-16 | T1 Dense baseline | 10.00% | 8,000 |
| STL-10 | EfficientNet-B0 | T1 Dense baseline | 34.25% | 8,000 |
| STL-10 | EfficientNet-B0 | T2 Structured channel pruning | 12.84% | 8,000 |
| STL-10 | EfficientNet-B0 | T3 Structured pruning + quantization | 12.74% | 8,000 |
| STL-10 | EfficientNet-B0 | T4 High compression + quantization | 10.00% | 8,000 |
| STL-10 | EfficientNet-B0 | T5 Sensitivity-guided mixed precision | 20.66% | 8,000 |

[Per-run evidence](../results/verified-five-tables)

## Results added in the 200-measurement release

| Dataset | Architecture | Protocol | Test accuracy | Test examples |
|---|---|---|---:|---:|
| SVHN | MobileNetV2 | T1 Dense baseline | 91.28% | 26,032 |
| SVHN | ResNet-18 | T1 Dense baseline | 91.76% | 26,032 |
| SVHN | ShuffleNetV2 | T1 Dense baseline | 87.63% | 26,032 |
| SVHN | VGG-16 | T1 Dense baseline | 19.59% | 26,032 |
| STL-10 | VGG-16 | T2 Structured channel pruning | 10.00% | 8,000 |
| STL-10 | VGG-16 | T3 Structured pruning + quantization | 10.00% | 8,000 |
| STL-10 | VGG-16 | T4 High compression + quantization | 10.00% | 8,000 |
| STL-10 | VGG-16 | T5 Sensitivity-guided mixed precision | 10.00% | 8,000 |

[Per-run evidence](../results/verified-five-tables)

## Results added in the 209-measurement release

| Dataset | Architecture | Protocol | Test accuracy | Test examples |
|---|---|---|---:|---:|
| SVHN | MobileNetV2 | T2 Structured channel pruning | 46.92% | 26,032 |
| SVHN | EfficientNet-B0 | T2 Structured channel pruning | 78.27% | 26,032 |
| SVHN | MobileNetV2 | T3 Structured pruning + quantization | 46.66% | 26,032 |
| SVHN | EfficientNet-B0 | T3 Structured pruning + quantization | 77.65% | 26,032 |
| SVHN | MobileNetV2 | T4 High compression + quantization | 23.71% | 26,032 |
| SVHN | EfficientNet-B0 | T4 High compression + quantization | 35.63% | 26,032 |
| SVHN | MobileNetV2 | T5 Sensitivity-guided mixed precision | 90.37% | 26,032 |
| SVHN | EfficientNet-B0 | T5 Sensitivity-guided mixed precision | 87.47% | 26,032 |
| EuroSAT | VGG-16 | T1 Dense baseline | 83.89% | 5,400 |

[Per-run evidence](../results/verified-five-tables)

## Results added in the 219-measurement release

| Dataset | Architecture | Protocol | Test accuracy | Test examples |
|---|---|---|---:|---:|
| SVHN | ResNet-18 | T2 Structured channel pruning | 86.92% | 26,032 |
| SVHN | ShuffleNetV2 | T2 Structured channel pruning | 59.91% | 26,032 |
| SVHN | ResNet-18 | T3 Structured pruning + quantization | 86.91% | 26,032 |
| SVHN | ShuffleNetV2 | T3 Structured pruning + quantization | 59.63% | 26,032 |
| SVHN | ResNet-18 | T4 High compression + quantization | 62.58% | 26,032 |
| SVHN | ShuffleNetV2 | T4 High compression + quantization | 30.32% | 26,032 |
| SVHN | ResNet-18 | T5 Sensitivity-guided mixed precision | 90.89% | 26,032 |
| SVHN | ShuffleNetV2 | T5 Sensitivity-guided mixed precision | 81.99% | 26,032 |
| EuroSAT | VGG-16 | T2 Structured channel pruning | 66.70% | 5,400 |
| EuroSAT | VGG-16 | T3 Structured pruning + quantization | 66.81% | 5,400 |

[Per-run evidence](../results/verified-five-tables)

## Results added in the 221-measurement release

| Dataset | Architecture | Protocol | Test accuracy | Test examples |
|---|---|---|---:|---:|
| EuroSAT | VGG-16 | T4 High compression + quantization | 44.06% | 5,400 |
| EuroSAT | VGG-16 | T5 Sensitivity-guided mixed precision | 83.41% | 5,400 |

[Per-run evidence](../results/verified-five-tables)

## Results added in the 225-measurement release

| Dataset | Architecture | Protocol | Test accuracy | Test examples |
|---|---|---|---:|---:|
| SVHN | VGG-16 | T2 Structured channel pruning | 19.59% | 26,032 |
| SVHN | VGG-16 | T3 Structured pruning + quantization | 19.59% | 26,032 |
| SVHN | VGG-16 | T4 High compression + quantization | 19.59% | 26,032 |
| SVHN | VGG-16 | T5 Sensitivity-guided mixed precision | 19.59% | 26,032 |

[Per-run evidence](../results/verified-five-tables)

## Results added in the 226-measurement release

| Dataset | Architecture | Protocol | Test accuracy | Test examples |
|---|---|---|---:|---:|
| MNIST | VGG-16 | T1 Dense baseline | 11.35% | 10,000 |

[Per-run evidence](../results/verified-five-tables)

## Results added in the 231-measurement release

| Dataset | Architecture | Protocol | Test accuracy | Test examples |
|---|---|---|---:|---:|
| CIFAR-10 | VGG-16 | T1 Dense baseline | 10.00% | 10,000 |
| MNIST | VGG-16 | T2 Structured channel pruning | 11.35% | 10,000 |
| MNIST | VGG-16 | T3 Structured pruning + quantization | 11.35% | 10,000 |
| MNIST | VGG-16 | T4 High compression + quantization | 11.35% | 10,000 |
| MNIST | VGG-16 | T5 Sensitivity-guided mixed precision | 11.35% | 10,000 |

[Per-run evidence](../results/verified-five-tables)

## Results added in the 232-measurement release

| Dataset | Architecture | Protocol | Test accuracy | Test examples |
|---|---|---|---:|---:|
| CIFAR-100 | VGG-16 | T1 Dense baseline | 1.00% | 10,000 |

[Per-run evidence](../results/verified-five-tables)

## Results added in the 240-measurement release

| Dataset | Architecture | Protocol | Test accuracy | Test examples |
|---|---|---|---:|---:|
| CIFAR-10 | VGG-16 | T2 Structured channel pruning | 10.00% | 10,000 |
| CIFAR-10 | VGG-16 | T3 Structured pruning + quantization | 10.00% | 10,000 |
| CIFAR-10 | VGG-16 | T4 High compression + quantization | 10.00% | 10,000 |
| CIFAR-10 | VGG-16 | T5 Sensitivity-guided mixed precision | 10.00% | 10,000 |
| CIFAR-100 | VGG-16 | T2 Structured channel pruning | 1.00% | 10,000 |
| CIFAR-100 | VGG-16 | T3 Structured pruning + quantization | 1.00% | 10,000 |
| CIFAR-100 | VGG-16 | T4 High compression + quantization | 1.00% | 10,000 |
| CIFAR-100 | VGG-16 | T5 Sensitivity-guided mixed precision | 1.00% | 10,000 |

[Per-run evidence](../results/verified-five-tables)
