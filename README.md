# CNN Optimization Benchmark and Life-Cycle Carbon Assessment

The manifest enumerates 480 primary architecture, dataset and algorithm combinations and 32 separate compression configurations. All entries are pending until experiments produce validated artifacts.

## Pilot protocol

The baseline trains randomly initialized MobileNetV2 with AdamW and cross-entropy. For CIFAR-10, it reserves 10% of the official training data by class for validation and evaluates the final checkpoint on the official test split. The input size, batch size, learning rate, training epochs and repetition seed must be explicit. The split is fixed across repetitions. The other registries preserve official test partitions where available, use all three official BloodMNIST partitions, and reserve a fixed stratified 20% EuroSAT test partition.

Record an immutable source revision. Each baseline writes environment and configuration JSON, split indices, checkpoint and weight files, metrics CSV, result JSON and SHA-256 checksums. Resume an interrupted run in the same output directory and runtime environment once an epoch checkpoint exists. Kaggle session-loss recovery requires a separately retained checkpoint and is pending.

Use the free Kaggle GPU quota and stop scaling until the full pilot has established runtime, memory and resource needs. The preparer bundles the local source into a private GPU notebook. The same baseline module can run in a CUDA-enabled local or Colab Python environment. For Kaggle, install the CLI and authenticate locally using the official [Kaggle CLI authentication guide](https://github.com/Kaggle/kaggle-cli/blob/main/docs/authentication.md).

    python -m unittest discover -s tests -v
    python -m cnnbench.manifest

Use the prepare command's help for the required scientific parameters and the submit and collect commands' help for time limits. Use a unique notebook slug per execution to prevent mixing outputs across versions.

    python -m cnnbench.kaggle_runner --help

## Measurement and experimental decisions

Baseline timing includes data loading within each phase. CUDA memory reports peak allocated tensor bytes. A validated NVML energy-counter delta measures energy for the GPU device across the synchronized phase when supported. Whole-device energy requires a separate meter. Report dataset-level test duration separately from warmed-up latency and throughput measurements.

Before running optimization, record the canonical papers and versions for all algorithms, including the ambiguous MGO and GMO abbreviations. Register the search space, objective, equal objective-evaluation budget, candidate training schedule and independent repetition seeds. Keep the test set outside search, calibration and model selection. For compression report actual achieved sparsity and shape reductions, calibration split and operator coverage, runtime and precision backend. Unsupported hardware configurations require an explicit reason. Masked weights alone establish sparsity.

Compare paired variants within the same device and energy boundary. Convert joules to kilowatt-hours and use documented region, period and intensity sources for preparation and deployment. Allocation uses manufacturing inventory and time share of hardware service life. Fix the allocated embodied footprint for each stated deployment scenario before computing the break-even. Publish the inventory boundary, allocation assumptions and uncertainty alongside calculated values. GPU-only totals are scoped to the GPU.

## Compression and search runners

Use the compression runner on a verified baseline directory. Structured pruning narrows the expansion channels and their coupled depthwise, projection and normalization tensors. Its target fraction applies to eligible expansion channels. Unstructured pruning targets convolution and linear weights and retains its masks during fine-tuning. Compare against a baseline measured on the same device and backend. The implemented INT8 backend uses static CPU quantization and reserves validation examples for calibration. INT4 is recorded as unsupported until a validated backend is available.

    python -m cnnbench.compression_run --help

Use the optimization runner for one independent seed and architecture/dataset/algorithm combination. It searches AdamW learning rate and weight decay in log space with a fixed candidate training budget. Candidate selection uses final validation loss. The finalist trains from scratch for its explicit final training budget and is evaluated once on the official or reserved test split. Search uses a shared seeded population per repetition and counts every objective evaluation. Each block allows four population batches. This gives Mountain Gazelle Optimizer a full generation per block because it evaluates four proposals per agent. The other primary implementations use four generations per block.

Install the MEALPY dependency in a Python environment supported by its NumPy constraint, such as Python 3.11. The local Python 3.14 source-compatibility check used MEALPY 3.0.3 with the installed NumPy 2 instead of its declared NumPy version. The primary manifest uses Mountain Gazelle Optimizer in the MGO slot. Moss Growth Optimization is a supplementary comparison and has no completed runs. GMO uses the Geometric Mean Optimizer equations.

- [MEALPY algorithm references](https://mealpy.readthedocs.io/en/latest/pages/support.html)
- [Mountain Gazelle Optimizer](https://www.sciencedirect.com/science/article/pii/S0965997822001831)
- [Geometric Mean Optimizer](https://doi.org/10.1007/s00500-023-08202-z)
- [Moss Growth Optimization](https://doi.org/10.1093/jcde/qwae080)

    python -m cnnbench.optimize_run --help

## Primary MobileNetV2 deployment study

[Research prompt and acceptance criteria](RESEARCH_PROMPT.md). The primary deployment experiment searches layer-specific compression and memory configurations using accuracy and deployment metrics. The existing AdamW search runner verifies the experiment and optimizer harness. Its output belongs to hyperparameter tuning and is not a result for the deployment study.

## Reproducible baseline notebook

Open [the MobileNetV2 CIFAR-10 notebook](notebooks/mobilenetv2_cifar10.ipynb) in Kaggle, Colab or a local Jupyter session with a CUDA-enabled PyTorch runtime. The notebook downloads the official dataset, logs training progress, writes the baseline artifacts and renders the verified results tables and graphs. The embedded baseline and report source match revision `0e5c999`. The notebook has no prefilled numerical results.

To generate the same report from collected artifacts:

    python -m pip install -r requirements-report.txt
    python -m cnnbench.report_baseline runs/kaggle-pilot-913ac4f/baseline runs/pilot-report

For the run links, provenance rules and executed notebook export, see [Experiment evidence and reproducibility](docs/experiment-evidence.md).

The [full factorial protocol](docs/factorial-benchmark.md) covers the expanded dataset, architecture, precision, pruning and optimizer axes.

Open the [executed research results notebook](notebooks/verified-research-results.ipynb) for the verified MobileNetV2 test results, hardware profiles, compression pilot, and ten-optimizer screening figures in one place.
