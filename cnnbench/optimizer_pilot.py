"""Run all ten optimizers on measured, validation-only CNN compression candidates."""
import argparse
import csv
import json
import platform
import statistics
import subprocess
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from torch import nn
from torch.utils.data import DataLoader

from .baseline import epoch_pass, hashes, write_json
from .compression import materialize_masks, prune_mobilenet
from .factorial import SEEDS
from .inference import benchmark, prepare_precision
from .kaggle_runner import verify
from .manifest import ALGORITHMS
from .multiobjective import deployment_search, nondominated
from .registry import load_splits, model_for, split_digest

METRICS = ("validation_error", "latency_s", "weights_bytes")
WEIGHTS = dict(validation_error=0.4, latency_s=0.25, weights_bytes=0.2)
PRUNING = [("none", 0.0), *product(("structured", "unstructured"), (0.1, 0.2, 0.3, 0.4))]
PRECISIONS = ("fp32", "int8")
POPULATION = 20
BLOCKS = 8


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def measure_candidates(source, data, threads):
    verify(source)
    config = json.loads((source / "config.json").read_text(encoding="utf-8"))
    if (config["model"], config["dataset"]) != ("mobilenet_v2", "cifar10"):
        raise ValueError("Expected a MobileNetV2 CIFAR-10 parent")
    (_, validation, _), indices = load_splits("cifar10", data, config["image_size"], download=False)
    if split_digest(indices) != config["split_sha256"]:
        raise ValueError("Validation split differs from parent")
    torch.set_num_threads(threads)
    device = torch.device("cpu")
    parent = model_for("mobilenet_v2", 10).eval()
    parent.load_state_dict(torch.load(source / "weights.pt", map_location=device, weights_only=True))
    loader = DataLoader(validation, batch_size=128)
    # Use training images for calibration only. Validation stays independent of calibration.
    (training, _, _), _ = load_splits("cifar10", data, config["image_size"], download=False)
    calibrate = []
    for images, _ in DataLoader(training, batch_size=128):
        calibrate.append(images)
        if len(calibrate) == 8:
            break
    latency_input = validation[0][0].unsqueeze(0)
    rows, raw = {}, []
    for (method, ratio), precision in product(PRUNING, PRECISIONS):
        if method == "none":
            from copy import deepcopy
            model, achieved = deepcopy(parent), 0.0
        else:
            model, masks, achieved = prune_mobilenet(parent, method, ratio)
            materialize_masks(masks)
        model = prepare_precision(model, precision, device, calibrate if precision == "int8" else None)
        score = epoch_pass(model, loader, device, nn.CrossEntropyLoss())
        timing = benchmark(model, latency_input, warmups=20, repeats=100)
        with TemporaryDirectory() as storage:
            weights = Path(storage) / "weights.pt"
            torch.save(model.state_dict(), weights)
            size = weights.stat().st_size
        key = f"{method}-{int(ratio * 100)}-{precision}"
        rows[key] = dict(candidate_id=key, pruning=method, target_fraction=ratio,
                         achieved_fraction=achieved, precision=precision, validation_examples=score["examples"],
                         validation_accuracy=score["accuracy"], validation_error=1-score["accuracy"],
                         latency_s=timing["median_batch_latency_s"], weights_bytes=size)
        raw.extend(dict(candidate_id=key, call=i, latency_s=value) for i, value in
                   enumerate(timing["raw_batch_latency_s"], 1))
        print(key, flush=True)
    return rows, raw, config


def run(source, data, output, threads):
    if output.exists():
        raise FileExistsError(output)
    candidates, timing, config = measure_candidates(source, data, threads)
    output.mkdir(parents=True)
    write_csv(output / "candidates.csv", list(candidates.values()))
    write_csv(output / "raw-latency.csv", timing)
    baseline = candidates["none-0-fp32"]
    scales = {metric: baseline[metric] for metric in METRICS}

    def decode(point):
        prune_index = min(int(point[0] * len(PRUNING)), len(PRUNING) - 1)
        method, ratio = PRUNING[prune_index]
        precision = PRECISIONS[min(int(point[1] * len(PRECISIONS)), len(PRECISIONS) - 1)]
        return f"{method}-{int(ratio*100)}-{precision}"

    convergence, winners = [], []
    for algorithm in ALGORITHMS:
        result = deployment_search(algorithm, lambda point, _: candidates[decode(point)],
                                   [0, 0], [1, 1], population=POPULATION, blocks=BLOCKS,
                                   seeds=SEEDS, scales=scales, ceilings={}, scalarizations=[WEIGHTS])
        for run in result["searches"]:
            for evaluation in run["evaluations"]:
                convergence.append(dict(algorithm=algorithm, seed=run["seed"],
                                        evaluation=evaluation["evaluation"],
                                        candidate_id=decode(evaluation["candidate"]),
                                        objective=evaluation["objective"],
                                        best_objective=evaluation["best_objective"]))
            winner = run["winner"]
            winners.append(dict(algorithm=algorithm, seed=run["seed"],
                                evaluations=len(run["evaluations"]),
                                objective=winner["objective"],
                                **candidates[decode(winner["candidate"])]))
    write_csv(output / "convergence.csv", convergence)
    write_csv(output / "winners.csv", winners)
    front = nondominated([{"feasible": True, "measurements": row} for row in candidates.values()], METRICS)
    write_csv(output / "pareto.csv", [row["measurements"] for row in front])
    write_json(output / "protocol.json", dict(
        track="offline lookup search over measured CPU validation grid",
        parent_revision=config["revision"], parent_checksums=hashes(source), source_revision=subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True).strip(),
        split_sha256=config["split_sha256"], platform=platform.platform(), torch=str(torch.__version__),
        quantized_engines=torch.backends.quantized.supported_engines, threads=threads,
        seeds=SEEDS, population=POPULATION, blocks=BLOCKS, candidate_evaluations=POPULATION*(1+4*BLOCKS),
        raw_weights=WEIGHTS, scale=scales, energy="unavailable", held_out_test="not evaluated"))
    render(output, candidates, winners, convergence, front)
    write_json(output / "checksums.json", hashes(output))


def render(output, candidates, winners, convergence, front):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    lines = ["# Ten-optimizer MobileNetV2 CIFAR-10 screening study", "",
             "The search used 18 measured candidates from the same checkpoint and validation split. "
             "Each optimizer received five seeds and 660 catalogue lookups per seed. Repeated lookups "
             "reuse the same measurement. The 660-evaluation budget is a separate screening protocol.",
             "", "| Algorithm | Mean winner score (lower is better) | Best winner score |",
             "|---|---:|---:|"]
    figure, axis = plt.subplots(figsize=(8, 4), layout="constrained")
    for algorithm in ALGORITHMS:
        scores = [row["objective"] for row in winners if row["algorithm"] == algorithm]
        lines.append(f"| {algorithm} | {statistics.mean(scores):.5f} | {min(scores):.5f} |")
        histories = [[row["best_objective"] for row in convergence
                      if row["algorithm"] == algorithm and row["seed"] == seed] for seed in SEEDS]
        axis.plot(range(1, len(histories[0])+1), [statistics.mean(values) for values in zip(*histories)],
                  label=algorithm)
    axis.set(xlabel="Catalogue evaluations", ylabel="Mean best scalarized score", xscale="log")
    axis.legend(ncol=2, frameon=False)
    figure.savefig(output / "convergence.png", dpi=220)
    plt.close(figure)
    figure, axis = plt.subplots(figsize=(7, 4), layout="constrained")
    for precision, color in zip(PRECISIONS, ("#0369a1", "#b45309")):
        rows = [row for row in candidates.values() if row["precision"] == precision]
        axis.scatter([row["latency_s"]*1000 for row in rows],
                     [row["validation_accuracy"]*100 for row in rows], label=precision,
                     color=color, s=[25+4*row["weights_bytes"]/2**20 for row in rows])
    points = [row["measurements"] for row in front]
    axis.scatter([row["latency_s"]*1000 for row in points],
                 [row["validation_accuracy"]*100 for row in points],
                 marker="o", facecolors="none", edgecolors="black", s=115, label="3-objective Pareto")
    axis.set(xlabel="Median CPU latency (ms)", ylabel="Validation accuracy (%)")
    axis.legend(frameon=False)
    figure.savefig(output / "pareto.png", dpi=220)
    plt.close(figure)
    lines += ["", "The exact Pareto archive was computed across the full measured catalogue. "
              "The chart projects three objectives onto two axes, with marker size reflecting model bytes. "
              "This small zero-shot grid uses validation accuracy and omits energy. It provides a "
              "pipeline check, with no held-out test claims or general optimizer rankings.",
              "", "![Convergence](convergence.png)", "", "![Pareto archive](pareto.png)", ""]
    (output / "results.md").write_text("\n".join(lines), encoding="utf-8", newline="\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive")
    run(args.source, args.data, args.output, args.threads)
