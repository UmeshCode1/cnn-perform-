# Experiment results

Start with the [research package](research-report/README.md) for the 150-page PDF, downloadable Excel workbook, Kaggle evidence, and file checksums.

| Study | Published evidence | Interpretation |
|---|---|---|
| Five-table scratch benchmark | [Master CSV](verified-five-tables/all-datasets-five-tables.csv), [Excel](verified-five-tables/verified-results-240-measured.xlsx), [executed notebook](../notebooks/verified-five-tables.ipynb), [figures](verified-five-table-figures/figures.pdf) | 240 measured cells across eight datasets, six architectures, and five protocols. |
| MobileNetV2 CIFAR-10 transfer training | [Metrics, training curves, and notebook](mobilenetv2-cifar10-transfer/results.md) | 94.77% held-out test accuracy under the transfer protocol. |
| Transfer compression | [Kaggle T4](mobilenetv2-transfer-compression-kaggle-t4/results.md), [CPU and RTX 4050](mobilenetv2-transfer-compression), [CPU grid](mobilenetv2-transfer-compression-cpu) | Compare timing within the same device and measurement protocol. |
| Layer sensitivity | [MNIST](mnist-mobilenetv2-layer-results), [Fashion-MNIST](fashion-mobilenetv2-layer-results), [ablation notebook](../notebooks/layerwise-and-ablation-results.ipynb) | Validation probes and recorded comparisons of fixed and guided settings. |
| Ten-optimizer screening | [Protocol, convergence, and Pareto results](mobilenetv2-ten-optimizer-screening/results.md) | Recorded MobileNetV2 CIFAR-10 screening. The broader [factorial benchmark](../docs/factorial-benchmark.md) remains a separate campaign. |

Use the [complete evidence index](../docs/results-index.md) to find original experiment bundles and checkpoint links. The [verification guide](../docs/experiment-evidence.md) explains measurement boundaries, reproducibility commands, and how incomplete results are tracked.
