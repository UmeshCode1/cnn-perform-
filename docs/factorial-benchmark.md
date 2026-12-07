# Full factorial benchmark protocol

The full factorial study treats each dataset, architecture, precision, pruning configuration and optimizer as an independent cell. It extends the 480 core architecture/dataset/optimizer identities and the original MobileNetV2 compression study. The screenshots supply the configuration options and requested protocol, while verified artifacts supply the measurements.

| Axis | Levels |
|---|---|
| Datasets | CIFAR-10, CIFAR-100, MNIST, Fashion-MNIST, SVHN, STL-10, EuroSAT, BloodMNIST and a defined 100-class ImageNet subset |
| Architectures | MobileNetV2, ResNet-18, ShuffleNetV2, SimpleCNN, VGG-16, EfficientNet-B0, MobileNetV4 and MambaVision |
| Precision | FP32, FP16, static INT8, dynamic INT8, supported INT4 and adaptive mixed precision |
| Pruning | Dense reference and three methods at 10%, 20%, 30% and 40% target pruning |
| Primary optimizers | ALO, WOA, Mountain Gazelle MGO, GOA, GWO, GMO, MVO, MFO, SCA and AOA |
| Repetitions | Five preset independent seeds in the manifest |

The generator emits 56,160 primary cells, corresponding to 280,800 repetitions before any compatibility exclusions. Moss Growth Optimization adds 5,616 supplementary cells. These counts describe planned configurations. Registered datasets and architecture names do not establish download, runtime or deployment compatibility.

    python -m cnnbench.factorial runs/full-factorial.csv
    python -m cnnbench.factorial runs/moss-factorial.csv --supplementary

## Protocol and acceptance

Use the screenshot's population of 20 and requested 30 iterations as the reference budget. Compare optimizers by counted candidate evaluations because Mountain Gazelle evaluates four proposals per agent per generation. Thirty generations for every algorithm would allocate different totals. The current equal-budget runner accepts complete four-batch blocks. Validate an explicit shared evaluation cutoff for the expanded study before starting ranked runs.

Use the requested screening scalarization with weights of 40% validation error, 25% latency, 20% measured model size and 15% measured energy. Record objective units, normalizers, hardware, feasibility limits, candidates and raw measurements. Missing energy makes the four-objective comparison unavailable for that run. Sensitivity, distillation, activation memory, physical edge evaluation and life-cycle assessment require their own measured inputs or documented calculations.

For every cell, retain the official or predefined split, architecture variant, parent checkpoint hash, seed, actual operator precision, realized pruning, source revision and environment. Classify any precision fallback by measured operator coverage. Dynamic INT8 must report which operators actually execute in INT8. Channel and filter pruning require distinct, documented implementations before being presented as distinct methods.

Use the pilot results to budget free accelerator time before expanding. The full factorial count is too large to infer completion or performance from a single pilot. Report measured, unsupported, and pending cells explicitly, and generate comparisons only for runs with comparable protocols.

## First compression pilot

[Results and latency graph](../results/mobilenetv2-cifar10-structured-int8-pilot/results.md) from the verified MobileNetV2 parent. The [ResNet-18 Kaggle baseline](https://www.kaggle.com/code/ummeshpatel/cnn-resnet18-cifar10-20ep) was submitted using the matching 20-epoch CIFAR-10 setup.

## Ten-optimizer screening

[Executed screening notebook](../results/mobilenetv2-ten-optimizer-screening/executed-results.ipynb) | [Tables and graphs](../results/mobilenetv2-ten-optimizer-screening/results.md) | [Protocol](../results/mobilenetv2-ten-optimizer-screening/protocol.json)

Ten algorithms each used the same five independent seeds and 660 objective lookups per seed. The 18 candidates were measured once using the same CPU and validation split. Across 50 searches, 49 selected static INT8 with 10% unstructured pruning. One MVO repetition selected dense static INT8. The most frequently selected candidate measured 69.34% validation accuracy and 5.630 ms median batch-1 CPU latency. The final test partition was reserved. This small catalogue screening provides early evidence, while the larger experiment and energy comparisons remain pending.
