# CNN Optimization Benchmark

Reproducible experiments for CNN training, pruning, quantization, optimizer screening, and hardware profiling. The five-table benchmark currently contains 126 measured rows from CIFAR-10, MNIST, Fashion-MNIST, EuroSAT, BloodMNIST, SVHN, and STL-10 across 240 protocol cells. The results index also links to the MobileNetV2 transfer-learning and hardware studies.

[Find all datasets, graphs, notebooks, and checkpoint links](docs/results-index.md).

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

Each run above evaluated all 10,000 official test images. The compression pilot combined three interventions. The layer and optimizer tables use validation data. Above 92% test accuracy remains a research target.

## Data and documentation

- [Layer-wise CSV](results/mobilenetv2-layerwise/layers.csv), [pruning ablation CSV](results/mobilenetv2-layerwise/matched-pruning.csv), and [architecture coverage CSV](results/mobilenetv2-layerwise/architecture-test-results.csv)
- [Run evidence, measurement boundaries, and audit](docs/experiment-evidence.md)
- [Factorial benchmark protocol and compatibility requirements](docs/factorial-benchmark.md)
- [Research scope and acceptance criteria](RESEARCH_PROMPT.md)
- [Core manifest](manifest.json), [completed MobileNetV2 Kaggle run](https://www.kaggle.com/code/ummeshpatel/cnn-cifar10-pilot-913ac4f), and [ResNet-18 Kaggle run](https://www.kaggle.com/code/ummeshpatel/cnn-resnet18-cifar10-20ep)

The expanded matrix contains 56,160 primary specifications before compatibility exclusions. Architecture rows without verified artifacts stay pending. GPU counter energy is reported separately from whole-device energy. Physical edge measurements and full factorial execution remain pending.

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

Use the official [Kaggle CLI authentication guide](https://github.com/Kaggle/kaggle-cli/blob/main/docs/authentication.md) for automated submission. Use the [experiment evidence guide](docs/experiment-evidence.md) to verify and export completed runs.

## Five-table report across eight datasets

[Excel results and charts](results/verified-five-tables/verified-results-126-measured.xlsx) | [PDF](results/verified-five-tables/verified-five-tables.pdf) | [Executed notebook](notebooks/verified-five-tables.ipynb) | [Master CSV](results/verified-five-tables/all-datasets-five-tables.csv)

The report follows the five-table template: dense, 30% structured FP32, 30% structured static INT8, 50% structured static INT8, and sensitivity-guided mixed INT8. It contains 240 protocol cells, with 50 measured rows and 114 pending. See the [evidence guide](docs/experiment-evidence.md#five-table-report) for the exact run conditions.


## Transfer-learning result: 94.77%

The separate transfer-learning notebook initializes MobileNetV2 with torchvision ImageNet V2 weights and trains for 30 epochs on CIFAR-10. It uses 96-pixel inputs, training-only random crops and flips, and a cosine learning-rate schedule. Checkpoint selection uses validation accuracy. The official test set is evaluated after selection.

[GitHub notebook](notebooks/mobilenetv2-transfer.ipynb) | [Open in Google Colab](https://colab.research.google.com/github/UmeshCode1/cnn-perform-/blob/main/notebooks/mobilenetv2-transfer.ipynb) | [Kaggle run](https://www.kaggle.com/code/ummeshpatel/cnn-mobilenetv2-cifar10-transfer)

The run achieved 94.77% on all 10,000 official CIFAR-10 test images. Epoch 26 was selected on the 5,000-image validation split. The [executed training results notebook](notebooks/completed-training-results.ipynb) includes this run, the scratch CIFAR-10 baseline, and the independent MNIST run. The transfer track uses a different initialization, resolution, augmentation and training schedule.

## Compression of the 94.77% transfer checkpoint

The [executed CPU compression notebook](notebooks/transfer-compression-cpu-results.ipynb) reports 20 matched FP32 and static-INT8 tests from the same checkpoint and preprocessing. See the [raw per-variant evidence and graphs](results/mobilenetv2-transfer-compression-cpu). These runs use the higher-accuracy transfer parent as a separate track from the original five-table scratch experiments.

The [executed transfer compression comparison](notebooks/transfer-compression-results.ipynb) includes all 41 measured CPU, RTX 4050, and guided variants, plus [raw per-call timings and provenance](results/mobilenetv2-transfer-compression). Dense FP16 achieved 94.75% with 4.43 MiB of serialized weights. The fixed 40% unstructured FP16 variant achieved 92.27%.
