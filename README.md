# CNN Optimization Benchmark

![Animated workflow for the CNN benchmark by Umesh Patel. 240 verified results across 8 datasets and 6 architectures.](docs/assets/benchmark-overview.gif)

**Research project by [Umesh Patel](https://github.com/UmeshCode1).** [Static overview](docs/assets/benchmark-overview.png) · [How to cite](CITATION.cff) · [MIT license](LICENSE)

A reproducible study of how pruning and quantization affect CNN accuracy and serialized weight size, with separate experiments for transfer learning, hardware profiling, and optimizer screening.

[Download the 150-page PDF](https://raw.githubusercontent.com/UmeshCode1/cnn-perform-/main/results/research-report/cnn-optimization-research-report.pdf) · [Download Excel](https://raw.githubusercontent.com/UmeshCode1/cnn-perform-/main/results/research-report/cnn-research-evidence.xlsx) · [Open the executed notebook](notebooks/verified-five-tables.ipynb)

[Protocol](#five-table-protocol) · [Figures](#figures-and-analyses) · [Kaggle evidence](#kaggle-evidence-and-measurement-scope) · [Reproduce](#reproduce-the-analysis) · [Citation and license](#citation-and-license)

## Results at a glance

| Study | Verified result | Evidence |
|---|---|---|
| Five-table scratch benchmark | **240 of 240 cells measured** across eight datasets, six architectures, and five protocols | [Master CSV](results/verified-five-tables/all-datasets-five-tables.csv) · [Dataset workbook](results/verified-five-tables/verified-results-240-measured.xlsx) |
| MobileNetV2 CIFAR-10 transfer | **94.77%** held-out accuracy on all 10,000 official test images | [Training results](results/mobilenetv2-cifar10-transfer/results.md) · [Kaggle notebook](https://www.kaggle.com/code/ummeshpatel/cnn-mobilenetv2-cifar10-transfer) |
| Transfer compression on Tesla T4 | **94.74%** with dense FP16 and **92.27%** with 40% unstructured FP16 | [T4 measurements and logs](results/mobilenetv2-transfer-compression-kaggle-t4/results.md) |
| Ten-optimizer screening | 18 measured MobileNetV2 CIFAR-10 candidates, five search seeds per optimizer, and 33,000 catalogue lookups | [Convergence, Pareto archive, and protocol](results/mobilenetv2-ten-optimizer-screening/results.md) |

The [research package](results/research-report/README.md) provides a PDF page guide, workbook tabs, file hashes, and provenance. The [results catalogue](results/README.md) organizes the original evidence by study.

## Five-table protocol

**Datasets:** CIFAR-10, CIFAR-100, MNIST, Fashion-MNIST, SVHN, STL-10, EuroSAT, and BloodMNIST.

**Architectures:** MobileNetV2, ResNet-18, ShuffleNetV2, VGG-16, SimpleCNN, and EfficientNet-B0.

| Table | Protocol | Nominal pruning |
|---|---|---:|
| T1 | Dense FP32 scratch baseline, 20 epochs | 0% |
| T2 | Structured pruning with FP32 | 30% |
| T3 | Structured pruning with static INT8 | 30% |
| T4 | Structured pruning with static INT8 | 50% |
| T5 | Sensitivity-guided pruning with mixed INT8 | 35% |

The four compression protocols evaluate frozen baseline checkpoints. Each row records its target, realized pruning, evaluation count, test accuracy, serialized weight bytes, and evidence reference. The transfer experiment uses ImageNet initialization, 96-pixel inputs, and a 30-epoch schedule. Its results are reported under the transfer protocol.

```mermaid
flowchart LR
    S["Dataset and recorded split"] --> B["Train FP32 baseline"]
    B --> V["Verify checkpoint"]
    V --> E["Evaluate baseline"]
    V --> C["Apply four compression protocols"]
    C --> T["Evaluate compressed models"]
    E --> A["Verify protocol and checksums"]
    T --> A
    A --> P["Publish CSV, Excel, notebook, and PDF"]
```

## Figures and analyses

![Kaggle T4 comparison of held-out accuracy, median latency, and serialized weights for dense FP32, dense FP16, and 40% unstructured FP16](docs/assets/t4-transfer-comparison.png)

Dense FP16 retained **94.74%** held-out accuracy and reduced serialized weights from **8.77 MiB to 4.43 MiB**. Median batch-1 latency increased from **4.51 ms to 5.49 ms** on the T4. [Full T4 variant table](results/mobilenetv2-transfer-compression-kaggle-t4/variants.csv)

![Held-out accuracy and serialized weight size across five protocols](results/verified-five-table-figures/accuracy-and-weights.png)

**Figure 1.** Five-table held-out accuracy (%) and serialized weight size (MiB).

![Kaggle T4 accuracy and batch-one inference latency](results/mobilenetv2-transfer-compression-kaggle-t4/latency-accuracy.png)

**Figure 2.** MobileNetV2 transfer variants on Tesla T4. The horizontal axis is batch-1 median latency in milliseconds.

[Figure plates](results/verified-five-table-figures/figures.pdf) · [Learning curves](results/verified-five-table-figures/validation-curves.png) · [Layer sensitivity and ablations](notebooks/layerwise-and-ablation-results.ipynb) · [Optimizer convergence](results/mobilenetv2-ten-optimizer-screening/convergence.png) · [Pareto plot](results/mobilenetv2-ten-optimizer-screening/pareto.png)

## Kaggle evidence and measurement scope

The [provenance register](results/research-report/experiment-provenance.csv) links every result to its published JSON and SHA-256 digest. It maps **162 results to 35 Kaggle notebooks**. Private notebook outputs may require owner sign-in. Checkpoint links and their source records are in the [evidence index](docs/results-index.md).

The five-table dataset and optimizer screening have different protocols. The screening reuses measured candidate results across search lookups. The broader 480-combination optimizer campaign, physical edge-device testing, and full life-cycle emissions assessment remain pending. GPU-only energy is identified by its measurement boundary. A missing whole-device power measurement stays blank. [Verification and measurement definitions](docs/experiment-evidence.md) · [Expanded factorial protocol](docs/factorial-benchmark.md)

## Reproduce the analysis

From a clone of the repository, install a PyTorch build appropriate for your device and the listed dependencies. Run the following from the repository root.

```bash
python -m pip install -r requirements.txt -r requirements-report.txt
python -m unittest discover -s tests -v
python scripts/build_research_report.py
```

The PDF builder reads the committed evidence and regenerates the report in `results/research-report/`. The [executed notebook](notebooks/verified-five-tables.ipynb) reads the companion result files. For training and new experiment submissions, see the [MobileNetV2 scratch notebook](notebooks/mobilenetv2_cifar10.ipynb), [transfer training notebook](notebooks/mobilenetv2-transfer.ipynb), [Kaggle CLI authentication guide](https://github.com/Kaggle/kaggle-cli/blob/main/docs/authentication.md), and [research manifest](manifest.json). The optimizer runtime is listed in [requirements-search.txt](requirements-search.txt).

## Repository map

| Directory | Purpose |
|---|---|
| [cnnbench/](cnnbench) | Dataset and model registries, training, compression, profiling, and optimization |
| [scripts/](scripts) | Execution and report generation |
| [notebooks/](notebooks) | Training notebooks and executed analyses |
| [results/](results) | Reports, tables, figures, and original result bundles |
| [docs/](docs) | Methodology, evidence index, and measurement boundaries |
| [tests/](tests) | Benchmark code checks |

## Citation and license

Cite Umesh Patel and the [CNN Optimization Benchmark](CITATION.cff) when using the project. Include the commit or artifact revision used in your analysis.

The repository's original software is released under the [MIT License](LICENSE). Third-party datasets, pretrained model weights, packages, and hosted notebook artifacts remain subject to their applicable terms.
