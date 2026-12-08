# Research data index

Verified snapshot for 8 December 2026. Results keep their original dataset, training track, precision, and device labels.

| Evidence | What is included |
|---|---|
| [Master CSV](../results/verified-five-tables/all-datasets-five-tables.csv) | 240 scratch-track protocol rows across eight datasets. Seven measured and 233 pending. |
| [Master Excel workbook](../results/verified-five-tables/verified-results-with-resnet18.xlsx), [PDF](../results/verified-five-tables/verified-five-tables.pdf), [executed notebook](../notebooks/verified-five-tables.ipynb) | The same coverage with dataset tables and the workbook's accuracy and size charts. |
| [ResNet-18 CIFAR-10](../results/resnet18-cifar10-kaggle-baseline) | Completed 20-epoch scratch run, 74.17% official test accuracy, raw metrics, learning curves, GPU telemetry, split indices and logs. |
| [MobileNetV2 transfer learning](../results/mobilenetv2-cifar10-transfer) | 94.77% official test accuracy, 30 epochs, learning curves, configuration, exact splits and logs. |
| [Transfer compression on CPU and RTX 4050](../results/mobilenetv2-transfer-compression) | 41 measured variants and 4,100 raw inference calls, plus layer sensitivity and the INT4 support check. |
| [Transfer compression on Kaggle T4](../results/mobilenetv2-transfer-compression-kaggle-t4) | 20 additional measured variants and 2,000 raw inference calls. Dense FP16 achieved 94.74%. |
| [Optimizer screening](../results/mobilenetv2-ten-optimizer-screening) | 18 measured candidates, 50 seeded searches, 33,000 recorded lookups, convergence and Pareto graphs. |
| [MNIST baseline](../results/simplecnn-mnist-cpu-baseline) | 88.31% official test accuracy, training curves, raw data and the held-out confusion matrix. |

Three of 48 dense baseline rows now have evidence in the original scratch protocol. Tables 2-5 each have one measured row. The transfer and hardware comparison rows use different protocols and do not fill pending master rows.

Original training checkpoints are available in the corresponding [ResNet-18 Kaggle output](https://www.kaggle.com/code/ummeshpatel/cnn-resnet18-cifar10-20ep/output), [MobileNetV2 scratch output](https://www.kaggle.com/code/ummeshpatel/cnn-cifar10-pilot-913ac4f/output), and [transfer output](https://www.kaggle.com/code/ummeshpatel/cnn-mobilenetv2-cifar10-transfer/output). The [Kaggle compression output](https://www.kaggle.com/code/ummeshpatel/cnn-transfer-compression-fp16/output) retains the T4 variants. Each published result bundle includes a checksum manifest.
