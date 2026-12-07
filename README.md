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
