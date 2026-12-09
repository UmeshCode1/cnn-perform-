# CNN Optimization Benchmark

**The five-table benchmark is complete.** All 240 protocol cells are measured across eight datasets, six CNN architectures, and five protocols. The datasets are CIFAR-10, CIFAR-100, MNIST, Fashion-MNIST, SVHN, STL-10, EuroSAT, and BloodMNIST.

## Start here

[Report downloads and page guide](results/research-report/README.md) · [Direct PDF download](https://raw.githubusercontent.com/UmeshCode1/cnn-perform-/main/results/research-report/cnn-optimization-research-report.pdf)

| Resource | Contents |
|---|---|
| [150-page research report](results/research-report/cnn-optimization-research-report.pdf) | 40 dataset/protocol tables, 48 model profiles, 10 optimizer screening profiles, 23 saved notebook outputs, and Kaggle provenance |
| [Research evidence workbook](results/research-report/cnn-research-evidence.xlsx) | All 240 evidence rows, matched Kaggle notebooks, transfer variants, optimizer winners, Pareto data, and MNIST sensitivity. |
| [Master CSV](results/verified-five-tables/all-datasets-five-tables.csv) and [Excel workbook](results/verified-five-tables/verified-results-240-measured.xlsx) | All 240 measured cells with protocol, accuracy, weight size, and evidence references |
| [Executed benchmark notebook](notebooks/verified-five-tables.ipynb) and [figure plates](results/verified-five-table-figures/figures.pdf) | Saved tables and plots |
| [Research data index](docs/results-index.md) | Raw records, run provenance, checkpoint links, and separate studies |

The separate MobileNetV2 CIFAR-10 transfer study achieved **94.77% held-out accuracy** in FP32. On Kaggle T4, dense FP16 achieved **94.74%** and 40% unstructured FP16 achieved **92.27%**. The five-table benchmark uses the scratch protocol described below.

## Experiment workflow

```mermaid
flowchart LR
    A["Dataset and recorded split"] --> B["20-epoch FP32 baseline"]
    B --> C["Verify parent checkpoint"]
    C --> D["Four frozen compression protocols"]
    B --> E["Held-out baseline evaluation"]
    D --> F["Held-out compression evaluation"]
    E --> G["Verify checksums and protocol"]
    F --> G
    G --> H["CSV, Excel, executed notebook, PDF"]
```

| Table | Protocol | Nominal pruning target |
|---|---|---:|
| T1 | Dense FP32 baseline | 0% |
| T2 | Structured pruning with FP32 | 30% |
| T3 | Structured pruning with static INT8 | 30% |
| T4 | Structured pruning with static INT8 | 50% |
| T5 | Sensitivity-guided pruning with mixed INT8 | 35% |

## Measured graphs

**Figure 1.** Held-out accuracy in percent and serialized weight size in MiB across the five-table benchmark.

![Held-out test accuracy and serialized weight size](results/verified-five-table-figures/accuracy-and-weights.png)

**Figure 2.** MobileNetV2 CIFAR-10 transfer variants on Kaggle Tesla T4. The horizontal axis shows batch-1 median latency in milliseconds. Accuracy uses the full official test split.

![Kaggle Tesla T4 latency and accuracy](results/mobilenetv2-transfer-compression-kaggle-t4/latency-accuracy.png)

[Coverage](results/verified-five-table-figures/coverage.png) · [Validation curves](results/verified-five-table-figures/validation-curves.png) · [Layer sensitivity](results/verified-five-table-figures/mnist-layer-sensitivity.png) · [Optimizer convergence](results/mobilenetv2-ten-optimizer-screening/convergence.png) · [Pareto archive](results/mobilenetv2-ten-optimizer-screening/pareto.png)

## Kaggle run evidence

The [per-cell provenance CSV](results/research-report/experiment-provenance.csv) links all 240 rows to the published result JSON and its SHA-256 digest. It also links 162 cells to 35 Kaggle notebooks using archived result matches and the documented CIFAR-10 pilot links. Private Kaggle outputs may require owner sign-in. Each cell retains its GitHub evidence link.

| Evidence | Source |
|---|---|
| CIFAR-10 scratch pilot | [Kaggle output](https://www.kaggle.com/code/ummeshpatel/cnn-cifar10-pilot-913ac4f/output) |
| CIFAR-10 MobileNetV2 transfer training | [Kaggle output](https://www.kaggle.com/code/ummeshpatel/cnn-mobilenetv2-cifar10-transfer/output) |
| Kaggle T4 compression variants | [Kaggle output](https://www.kaggle.com/code/ummeshpatel/cnn-transfer-compression-fp16/output) |
| All linked Kaggle runs | [Excel Kaggle Runs tab](results/research-report/cnn-research-evidence.xlsx) and the notebook index in the [PDF](results/research-report/cnn-optimization-research-report.pdf) |

## Executed notebooks

| Notebook | What it contains |
|---|---|
| [Five-table benchmark](notebooks/verified-five-tables.ipynb) | Executed dataset tables, scratch-baseline accuracy, and compression comparisons |
| [Layer-wise results and ablations](notebooks/layerwise-and-ablation-results.ipynb) | Block sensitivity, fixed versus sensitivity-guided pruning, quantization-only controls, SCA comparison, and architecture coverage |
| [Verified results overview](notebooks/verified-research-results.ipynb) | Held-out accuracy, size, energy, memory, latency, convergence, and Pareto plots |
| [Ten-optimizer screening](results/mobilenetv2-ten-optimizer-screening/executed-results.ipynb) | Five seeds per optimizer, convergence and Pareto figures, with per-evaluation data |
| [Kaggle T4 pilot](results/mobilenetv2-cifar10-kaggle-pilot/executed-results.ipynb) | Completed 20-epoch baseline with measured GPU telemetry |
| [CPU diagnostic](results/mobilenetv2-cifar10-cpu-diagnostic/executed-results.ipynb) | Completed one-epoch run and CPU inference profile |

The executed notebooks include saved tables and figures. To rerun the cells, clone the repository so the notebooks can read their companion result files. Use the separate [training notebook](notebooks/mobilenetv2_cifar10.ipynb) to train the baseline from scratch.

## Published results

| MobileNetV2 run | Official test accuracy | Serialized weights |
|---|---:|---:|
| [CPU diagnostic, 1 epoch](results/mobilenetv2-cifar10-cpu-diagnostic/results.md) | 39.63% | 8.76 MiB |
| [Dense FP32, Kaggle T4, 20 epochs](results/mobilenetv2-cifar10-kaggle-pilot/results.md) | 69.89% | 8.77 MiB |
| [Structured pruning, distillation, static INT8](results/mobilenetv2-cifar10-structured-int8-pilot/results.md) | 70.41% | 2.13 MiB |

Each run above evaluated all 10,000 official test images. The compression pilot combined three interventions. The layer and optimizer tables use validation data. The transfer study below documents the measured configurations above 92%.

## Data and documentation

- [Layer-wise CSV](results/mobilenetv2-layerwise/layers.csv), [pruning ablation CSV](results/mobilenetv2-layerwise/matched-pruning.csv), and [architecture coverage CSV](results/mobilenetv2-layerwise/architecture-test-results.csv)
- [Run evidence, measurement boundaries, and audit](docs/experiment-evidence.md)
- [Factorial benchmark protocol and compatibility requirements](docs/factorial-benchmark.md)
- [Research scope and acceptance criteria](RESEARCH_PROMPT.md)
- [Core manifest](manifest.json), [completed MobileNetV2 Kaggle run](https://www.kaggle.com/code/ummeshpatel/cnn-cifar10-pilot-913ac4f), and [ResNet-18 Kaggle run](https://www.kaggle.com/code/ummeshpatel/cnn-resnet18-cifar10-20ep)

The expanded matrix contains 56,160 primary specifications before compatibility exclusions. The expanded matrix has a separate execution status from the completed five-table benchmark. GPU counter energy is reported separately from whole-device energy. Physical edge measurements and full factorial execution remain pending.

## Repository layout

| Location | Contents |
|---|---|
| [cnnbench/](cnnbench) | Model and dataset registries, training, compression, profiling, and benchmark execution |
| [scripts/](scripts) | Experiment orchestration and report generation |
| [notebooks/](notebooks) | Reproduction notebooks and executed analysis |
| [results/](results) | Result catalogue, raw evidence, workbooks, figures, and PDF |
| [docs/](docs) | Experiment protocols, verification boundaries, and source index |
| [tests/](tests) | Unit and regression tests for the benchmark code |

## Reproduce the study

Install a compatible PyTorch build for your device and the dependencies in [requirements.txt](requirements.txt). Install [report dependencies](requirements-report.txt) for the executed exports. The optimizer runtime is specified in [requirements-search.txt](requirements-search.txt) and the factorial protocol.

```sh
python -m unittest discover -s tests -v
python -m cnnbench.baseline --help
python -m cnnbench.kaggle_runner --help
python -m cnnbench.layer_results --help
python -m cnnbench.optimizer_pilot --help
python -m cnnbench.factorial runs/full-factorial.csv
```

Regenerate the detailed PDF from the repository root with `python scripts/build_research_report.py`. The source data and plotted evidence are committed alongside the report.

Use the official [Kaggle CLI authentication guide](https://github.com/Kaggle/kaggle-cli/blob/main/docs/authentication.md) for automated submission. Use the [experiment evidence guide](docs/experiment-evidence.md) to verify and export completed runs.

## Five-table report across eight datasets

[Excel results and charts](results/verified-five-tables/verified-results-240-measured.xlsx) | [PDF](results/verified-five-tables/verified-five-tables.pdf) | [Executed notebook](notebooks/verified-five-tables.ipynb) | [Master CSV](results/verified-five-tables/all-datasets-five-tables.csv)

The report follows the five-table template: dense, 30% structured FP32, 30% structured static INT8, 50% structured static INT8, and sensitivity-guided mixed INT8. It contains 240 measured protocol cells with zero pending. See the [evidence guide](docs/experiment-evidence.md#five-table-report) for the exact run conditions.


## Transfer-learning result: 94.77%

The separate transfer-learning notebook initializes MobileNetV2 with torchvision ImageNet V2 weights and trains for 30 epochs on CIFAR-10. It uses 96-pixel inputs, training-only random crops and flips, and a cosine learning-rate schedule. Checkpoint selection uses validation accuracy. The official test set is evaluated after selection.

[GitHub notebook](notebooks/mobilenetv2-transfer.ipynb) | [Open in Google Colab](https://colab.research.google.com/github/UmeshCode1/cnn-perform-/blob/main/notebooks/mobilenetv2-transfer.ipynb) | [Kaggle run](https://www.kaggle.com/code/ummeshpatel/cnn-mobilenetv2-cifar10-transfer)

The run achieved 94.77% on all 10,000 official CIFAR-10 test images. Epoch 26 was selected on the 5,000-image validation split. The [executed training results notebook](notebooks/completed-training-results.ipynb) includes this run, the scratch CIFAR-10 baseline, and the independent MNIST run. The transfer track uses a different initialization, resolution, augmentation and training schedule.

## Compression of the 94.77% transfer checkpoint

The [executed CPU compression notebook](notebooks/transfer-compression-cpu-results.ipynb) reports 20 matched FP32 and static-INT8 tests from the same checkpoint and preprocessing. See the [raw per-variant evidence and graphs](results/mobilenetv2-transfer-compression-cpu). These runs use the higher-accuracy transfer parent as a separate track from the original five-table scratch experiments.

The [executed transfer compression comparison](notebooks/transfer-compression-results.ipynb) includes all 41 measured CPU, RTX 4050, and guided variants, plus [raw per-call timings and provenance](results/mobilenetv2-transfer-compression). Dense FP16 achieved 94.75% with 4.43 MiB of serialized weights. The fixed 40% unstructured FP16 variant achieved 92.27%.
