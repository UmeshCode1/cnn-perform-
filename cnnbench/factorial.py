"""Enumerate the requested factorial study independently of its execution state."""
import argparse
import csv
from itertools import product
from pathlib import Path

from .manifest import ALGORITHMS, ARCHITECTURES, DATASETS

MODELS = (*ARCHITECTURES, "mobilenet_v4", "mambavision")
BENCHMARK_DATASETS = (*DATASETS, "imagenet100_subset")
PRECISIONS = ("fp32", "fp16", "int8_static", "int8_dynamic", "int4", "adaptive_mixed")
RATIOS = (10, 20, 30, 40)
PRUNING = (("none", 0), *product(("structured_channel", "structured_filter",
                                  "unstructured_magnitude"), RATIOS))
SEEDS = (3407, 4211, 5939, 7121, 9173)
MEASUREMENT_SPECS = {
    "accuracy": "held-out test top-1 after validation-only selection",
    "latency": "warmed, synchronized calls at a fixed batch size",
    "model_size": "actual deployed artifact bytes",
    "energy": "device energy counter or external meter with explicit boundary",
}
OBJECTIVE_WEIGHTS = dict(accuracy_error=0.40, latency=0.25, model_size=0.20, energy=0.15)
POPULATION = 20
REQUESTED_ITERATIONS = 30


def coverage_flags(architecture, dataset, precision, pruning, algorithm):
    flags = []
    if dataset == "imagenet100_subset":
        flags.append("dataset_manifest_and_licensed_source_required")
    if architecture not in ARCHITECTURES:
        flags.append("exact_model_variant_and_adapter_required")
    if precision in {"int4", "int8_dynamic", "adaptive_mixed"}:
        flags.append("precision_backend_or_operator_coverage_unverified")
    if pruning == "structured_filter" or (pruning == "structured_channel" and architecture != "mobilenet_v2"):
        flags.append("structured_pruning_adapter_unverified")
    if algorithm == "MOSS_MGO":
        flags.append("supplementary_optimizer_implementation_unverified")
    flags.append("factorial_execution_and_measurement_unverified")
    return flags


def matrix(*, supplementary=False):
    algorithms = ("MOSS_MGO",) if supplementary else ALGORITHMS
    for dataset, architecture, precision, (pruning, ratio), algorithm in product(
            BENCHMARK_DATASETS, MODELS, PRECISIONS, PRUNING, algorithms):
        key = (dataset, architecture, precision, pruning, str(ratio), algorithm)
        yield dict(experiment_id="--".join(key), dataset=dataset, architecture=architecture,
                   precision=precision, pruning=pruning, target_pruning_percent=ratio,
                   algorithm=algorithm, scope="supplementary" if supplementary else "primary",
                   repetitions=len(SEEDS), seeds=";".join(map(str, SEEDS)),
                   population=POPULATION, requested_iterations=REQUESTED_ITERATIONS,
                   execution_status="configured", evidence="experiment_specification",
                   prerequisites=";".join(coverage_flags(
                       architecture, dataset, precision, pruning, algorithm)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--supplementary", action="store_true")
    args = parser.parse_args()
    rows = matrix(supplementary=args.supplementary)
    first = next(rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=first.keys())
        writer.writeheader()
        writer.writerow(first)
        writer.writerows(rows)


if __name__ == "__main__":
    main()
