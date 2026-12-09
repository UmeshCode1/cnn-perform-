# Experiment evidence and reproducibility

## Study and run links

| Record | Location |
|---|---|
| Implemented study protocol and deliverables | [Research brief](../RESEARCH_PROMPT.md) |
| Training notebook | [MobileNetV2/CIFAR-10](../notebooks/mobilenetv2_cifar10.ipynb) |
| Primary GPU pilot | [Kaggle notebook](https://www.kaggle.com/code/ummeshpatel/cnn-cifar10-pilot-913ac4f) |
| GPU execution status and console | [Kaggle logs](https://www.kaggle.com/code/ummeshpatel/cnn-cifar10-pilot-913ac4f/log) |
| Primary matrix and compression specifications | [Manifest](../manifest.json) |

The Kaggle pilot uses seed 3407, 20 epochs, 32 by 32 images, and batch size 128. The official training partition supplies 45,000 training images and 5,000 class-stratified validation images. The 10,000 official test images are reserved for final evaluation. The run records the exact selected indices and their SHA-256 digest.

The local CPU diagnostic uses the same dataset, partition, model and seed, with one epoch. It is an independent diagnostic run with its own artifact bundle. Its accuracy and runtime apply only to that configuration. The GPU pilot and optimizer/compression benchmark have their own execution and verification requirements.

## Provenance and publication

The baseline runner outputs configuration and environment information, the exact partition indices, an epoch-boundary training checkpoint, final weights, raw per-phase metrics and checksums. Verification checks the bundle before the reporter creates its tables and graphs. Exported notebook outputs are executed from that report. Published result bundles retain the original full-bundle checksums, a copy of the run configuration and raw metrics, and checksums for the published files.

Model-file size is serialized checkpoint size. Peak CUDA allocation is GPU tensor allocation. GPU counter energy, whole-device energy and physical edge metrics each require a corresponding instrument or supported telemetry path. Unavailable values remain explicitly unmeasured.

The manifest tracks configured combinations. A result derived from analytical scaling, estimates or literature retains its own provenance and does not enter empirical rankings. The earlier project's database and API are outside this checkout.

## Export a verified run

Install the report dependencies in the environment used to execute the notebook. Run the exporter against a completed artifact directory.

    python -m pip install -r requirements-report.txt
    python -m cnnbench.export_notebook <artifact-directory> <new-report-directory> --label "Run description"

## First verified result bundle

[Executed CPU diagnostic notebook](../results/mobilenetv2-cifar10-cpu-diagnostic/executed-results.ipynb) | [Results and graphs](../results/mobilenetv2-cifar10-cpu-diagnostic/results.md) | [Raw training metrics](../results/mobilenetv2-cifar10-cpu-diagnostic/epoch-metrics.csv) | [Raw CPU inference timings](../results/mobilenetv2-cifar10-cpu-diagnostic/cpu-inference.json)

The accuracy table uses the full 10,000-image official test partition. CPU latency uses one validation image, batch size 1, four PyTorch threads, 20 warm-up calls and 100 timed calls. The graph reports the distribution of those timed calls. The one-epoch training plot has one observed point per series. No GPU energy, whole-device power, physical edge RAM or deployment flash measurements were collected in this CPU run.

Reproduce the training diagnostic with the pinned revision recorded in the published configuration, and export it from a CUDA-independent Python environment:

    git rev-parse HEAD
    python -m cnnbench.baseline --device cpu --data data --download --output runs/cifar10-cpu-diagnostic --epochs 1 --seed 3407 --image-size 32 --batch-size 128 --lr 0.001 --revision <git-commit>
    python -m cnnbench.export_notebook runs/cifar10-cpu-diagnostic runs/cifar10-cpu-report --label "MobileNetV2 CIFAR-10 CPU diagnostic" --cpu-data data --threads 4

## Completed Kaggle GPU pilot

[Executed GPU notebook](../results/mobilenetv2-cifar10-kaggle-pilot/executed-results.ipynb) | [Results and graphs](../results/mobilenetv2-cifar10-kaggle-pilot/results.md) | [Raw metrics](../results/mobilenetv2-cifar10-kaggle-pilot/epoch-metrics.csv)

The 20-epoch from-scratch baseline completed and passed artifact verification. It achieved 69.89% accuracy on the official test set. The separate MobileNetV2 CIFAR-10 transfer protocol achieved 94.77% on the official test set. GPU counter energy and CUDA allocation are available for the scratch pilot. Whole-device energy and physical edge performance remain pending. [Transfer run evidence](../results/mobilenetv2-cifar10-transfer/results.md)

## Evidence audit

Recomputed checksums for all three published bundles and compared the published copies of run configurations, metrics and result JSON to their source hashes where present. Verified the CIFAR-10 archive against torchvision's published archive MD5 and recreated the exact split recorded by both baseline runs. The 45,000 training and 5,000 validation indices are disjoint and jointly cover the official training partition. The separate official test partition contains 10,000 images.

For both executed notebooks, verified the notebook schema, execution counts, test value agreement with the raw CSV, and byte-for-byte agreement between embedded PNGs and published figures. The INT8 pilot records the verified dense parent's bundle digest. Its saved state contains 52 signed INT8 tensors. Runtime operator-by-operator coverage has not been profiled.

The pilot audit above covers one CPU diagnostic, one GPU baseline, and one compression pilot. The subsequent five-table campaign published 240 measured cells. [Complete research package](../results/research-report/README.md) They do not establish optimizer rankings, reproducibility across seeds, a causal compression speedup, physical-edge performance, or a life-cycle carbon total. The expanded matrix contains 56,160 unique primary and 5,616 unique supplementary specifications.

## Layer-wise and architecture results

The [executed layer and ablation notebook](../notebooks/layerwise-and-ablation-results.ipynb) uses the verified Kaggle MobileNetV2 checkpoint and its 5,000-image validation split. The [published tables](../results/mobilenetv2-layerwise) include 16 single-block measurements, the matched pruning controls, and the six-architecture official-test coverage table.

Each single-block probe removes approximately 20% of its expansion channels and records the percentage-point change in validation accuracy. Fixed and sensitivity-guided FP32 variants each remove 1,420 expansion channels. Parameter totals differ because expansion channels in different blocks couple to different weight shapes. The guided allocation uses the same validation split as its sensitivity measurements, so independent test evaluation is pending. The SCA comparator is exploratory. Its manual setting was chosen after screening and lacks a predefined deployment ceiling or measured energy objective.

## Five-table report

The [PDF](../results/verified-five-tables/verified-five-tables.pdf) and [executed notebook](../notebooks/verified-five-tables.ipynb) present the same 240 records. The source template supplies the presentation structure. The published rows use the original MobileNetV2 GPU checkpoint and independent CPU evaluations of compressed variants. Each compression run is zero-shot, with no fine-tuning or distillation. Static INT8 is calibrated exclusively on validation examples. Every reported accuracy uses the official 10,000-image CIFAR-10 test split.

To reproduce Tables 2-4, set OMP_NUM_THREADS and MKL_NUM_THREADS to 4 and run the command below three times. Use run names structured30-fp32, structured30-int8, and structured50-int8 with the corresponding fraction and precision. Retain the original parent bundle for provenance checks.

    python -m cnnbench.compression_run --baseline runs/kaggle-pilot-913ac4f/baseline --output runs/pdf-table-<run-name> --revision <commit> --device cpu --method structured --fraction <0.3-or-0.5> --precision <fp32-or-int8> --finetune-epochs 0 --seed 3407 --batch-size 128 --lr 0.001 --distillation-weight 0
    python -m cnnbench.five_table_report runs/kaggle-pilot-913ac4f/baseline runs runs/rebuilt-five-tables

PDF generation requires ReportLab. The 20% compression pilot with distillation and the validation-only sensitivity ablation remain available in their corresponding notebooks.

The scratch campaign reads pending cells from the published CSV. Use `python -m cnnbench.master_scratch_campaign --help` for its inputs and `--plan` to inspect the selected protocols without launching training. The work directory retains per-run logs, checkpoints, and a status file. A pending model with a queued or running Kaggle baseline is deferred until artifacts are collected. Running the campaign again uses completed checkpoints to resume the work.

To include verified local campaign artifacts in the master report, pass its work directory with `--campaign-root`. Use `--collected-root` for the Kaggle dispatcher outputs. EuroSAT uses a deterministic stratified held-out split from the registered dataset.


Table 5 used validation-derived sensitivity ranks to allocate a 35% expansion-channel removal budget and preserve the four most sensitive expansion blocks in FP32. Other eligible convolutions used static INT8, calibrated on 2,048 training images. The converted graph contained 40 INT8 and 12 FP32 convolution modules. The frozen configuration achieved 64.71% on the official 10,000-image test set, with 1,901,427 bytes of serialized weights and 5.577 ms median batch-1 CPU latency. Results are specific to this checkpoint and execution environment.

    python -m cnnbench.guided_mixed runs/kaggle-pilot-913ac4f/baseline results/mobilenetv2-layerwise data runs/pdf-table-guided35-mixed --revision <commit>

The [Excel workbook](../results/verified-five-tables/verified-results-15-measured.xlsx) includes the eight dataset sheets and measured accuracy and model-size charts.

## Independent MNIST baseline

The [executed results notebook](../results/simplecnn-mnist-cpu-baseline/executed-results.ipynb) contains the 20-epoch scratch SimpleCNN run, raw epoch metrics, CPU latency and serialized model size. The final epoch checkpoint achieved 88.31% on all 10,000 official MNIST test images. Training and validation used 54,001 and 5,999 official training images, respectively. The validation curve fluctuated substantially during training, and the final test result uses the fixed final-epoch rule.

## Completed CIFAR-10 transfer run

The [executed training results notebook](../notebooks/completed-training-results.ipynb) compares the published training tracks and retains their dataset and protocol labels. The [transfer bundle](../results/mobilenetv2-cifar10-transfer) includes the raw 30-epoch CSV, execution log, exact split indices, metrics, GPU-only telemetry and artifact checksums. The original checkpoint and weights are retained in the [Kaggle outputs](https://www.kaggle.com/code/ummeshpatel/cnn-mobilenetv2-cifar10-transfer/output).

The transfer run selected epoch 26 at 95.52% validation accuracy and achieved 94.77% on 10,000 official CIFAR-10 test images. Training phases totaled 1,423.51 seconds and 92.14 kJ on the GPU-only counter. The run uses the same CIFAR-10 split as the scratch baseline, with different training settings. It remains a separate transfer-learning result. Compression results in the five-table workbook refer to the original scratch parent checkpoint.

## Transfer checkpoint compression

The [CPU compression sweep](../results/mobilenetv2-transfer-compression-cpu) completed 20 fixed conversions of the 94.77% parent using the exact recorded 96-pixel preprocessing and official test split. Dense static INT8 achieved 92.11% test accuracy with 2,649,303 serialized bytes. Static INT8 with 20% and 30% unstructured pruning reached 92.01% and 91.77%, respectively, at the same serialized size. The masks create zero weights in the existing tensors. This export uses dense storage, so it does not establish a sparse speed or size benefit beyond quantization.

Uniform structured channel pruning at 10% without retraining fell to 23.89% in FP32. Dependency-aware slicing in a representative block was checked against directly masking the same removed channels at the projection input. FP16 on GPU and sensitivity-guided mixed precision are separate measurements.

The transfer-specific sensitivity study measured 16 expansion blocks. The 35% guided mixed-precision variant contained 40 INT8 and 12 FP32 convolution modules and achieved 13.13% on the official CIFAR-10 test split. Single-block validation rankings did not preserve accuracy when this zero-shot pruning plan was applied jointly. The [layer sensitivity CSV](../results/mobilenetv2-transfer-compression-cpu/sensitivity-layers.csv) records the measured block effects for this parent.

### Completed matched GPU controls

The local RTX 4050 ran all 20 matched FP32 and FP16 configurations. The initial 128-image evaluation batch triggered a CUDA allocation error, so the completed GPU results use a 16-image evaluation batch. Every configuration still evaluated all 10,000 official test images, and all latency results use batch size 1. Dense FP16 retained 94.75% at 4,648,459 serialized bytes. Unstructured magnitude pruning at 40% with FP16 retained 92.27% at the same size. GPU-only readings are preserved where available. Whole-device power and physical edge performance remain unmeasured. The local backend reports INT4 unsupported.

See the [combined notebook](../notebooks/transfer-compression-results.ipynb) and [41-variant evidence bundle](../results/mobilenetv2-transfer-compression).
