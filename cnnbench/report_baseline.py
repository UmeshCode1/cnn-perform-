"""Generate publication tables and graphs from a verified baseline bundle."""
import argparse
import csv
import json
from pathlib import Path

from .kaggle_runner import verify


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def report(source, output):
    verify(source)
    result = read_json(source / "result.json")
    config = read_json(source / "config.json")
    with (source / "metrics.csv").open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != 2 * config["epochs"] + 1:
        raise ValueError("Incomplete baseline phase history")
    if rows[-1]["phase"] != "test" or float(rows[-1]["accuracy"]) != result["test"]["accuracy"]:
        raise ValueError("Test summary and CSV disagree")

    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    output.mkdir(parents=True, exist_ok=False)
    history = result["history"]
    unit = 2**20
    phase_summary = {}
    for stage in ("train", "validation", "test"):
        values = [entry[stage] for entry in history] if stage != "test" else [result["test"]]
        energy = [value.get("gpu_only_energy_j") for value in values]
        memory = [value.get("peak_cuda_allocated_bytes") for value in values]
        phase_summary[stage] = (
            sum(value["seconds"] for value in values),
            sum(energy) if all(value is not None for value in energy) else None,
            max(memory) / unit if all(value is not None for value in memory) else None,
        )

    test = result["test"]
    selected_epoch = result.get("test_checkpoint_epoch", config["epochs"])
    selected = history[selected_epoch - 1]["validation"]["accuracy"]
    recipe = config.get("recipe", "scratch")
    lines = [f'# {config["model"]} on {config["dataset"]}', "",
             f'Run with seed {config["seed"]} for {config["epochs"]} epochs on '
             f'{config.get("gpu") or config["device"]}. Source revision `{config["revision"]}`.',
             f'Training recipe: {recipe}. Test checkpoint: epoch {selected_epoch}. '
             f'Validation accuracy at that checkpoint: {selected:.2%}.',
             "", "| Held-out accuracy | Test examples | Serialized weights |",
             "|---:|---:|---:|",
             f'| {test["accuracy"]:.2%} | {test["examples"]:,} | '
             f'{result["serialized_weights_bytes"] / unit:.2f} MiB |', "",
             "| Phase | Elapsed (s) | GPU-only energy (J) | Peak CUDA allocated (MiB) |",
             "|---|---:|---:|---:|"]
    for stage, measures in phase_summary.items():
        cells = ["Unavailable" if value is None else f"{value:,.2f}" for value in measures]
        lines.append("| " + " | ".join([stage.capitalize(), *cells]) + " |")
    lines += ["", "Whole-device energy and physical edge measurements are pending.",
              "Elapsed time includes data loading within the timed phases.",
              "Peak CUDA allocated memory measures PyTorch GPU allocations.",
              "", "![Training and validation curves](learning-curves.png)", "",
              "![Runtime, GPU memory and GPU energy by epoch](resources.png)", ""]
    (output / "results.md").write_text("\n".join(lines), encoding="utf-8")
    (output / "epoch-metrics.csv").write_bytes((source / "metrics.csv").read_bytes())

    epochs = [row["epoch"] for row in history]
    stages = ("train", "validation")
    colors = ("#0369a1", "#b45309")
    figures = (
        ("learning-curves", (("accuracy", "Accuracy (%)", 100), ("loss", "Cross-entropy", 1))),
        ("resources", (("seconds", "Elapsed time (s)", 1),
                       ("peak_cuda_allocated_bytes", "CUDA allocation (MiB)", 1 / unit),
                       ("gpu_only_energy_j", "GPU-only energy (J)", 1))),
    )
    for filename, fields in figures:
        fig, axes = plt.subplots(1, len(fields), figsize=(4.4 * len(fields), 3.4),
                                 layout="constrained")
        for axis, (key, label, scale) in zip(axes, fields):
            available = False
            for stage, color in zip(stages, colors):
                values = [(row["epoch"], row[stage].get(key)) for row in history]
                measured = [(epoch, value * scale) for epoch, value in values if value is not None]
                if measured:
                    axis.plot(*zip(*measured), marker="o", markersize=3,
                              label=stage.title(), color=color)
                    available = True
            axis.set(xlabel="Epoch", ylabel=label, xlim=(0.75, max(epochs) + 0.25))
            axis.grid(axis="y", alpha=0.2)
            if key == "accuracy" and recipe == "imagenet-transfer":
                axis.axhline(90, color="#475569", linestyle="--", linewidth=0.9,
                             label="90% target")
                axis.axvline(selected_epoch, color="#94a3b8", linestyle=":", linewidth=0.9,
                             label="Selected epoch")
            if available:
                axis.legend(frameon=False)
            else:
                axis.text(0.5, 0.5, "Unavailable", transform=axis.transAxes,
                          ha="center", va="center")
        fig.savefig(output / f"{filename}.png", dpi=300)
        fig.savefig(output / f"{filename}.svg")
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    report(args.source, args.output)


if __name__ == "__main__":
    main()
