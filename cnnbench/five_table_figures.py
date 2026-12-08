"""Export paper figures from the verified five-table benchmark evidence."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

from .five_table_report import DATASETS, MODELS, TABLES, digest

COLORS = ("#0072B2", "#D55E00", "#009E73", "#CC79A7", "#746000", "#56B4E9")
MARKERS = ("o", "s", "^", "D", "v", "P")


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def verify_bundle(path):
    for name, expected in json.loads((path / "checksums.json").read_text()).items():
        if Path(name).name != name or digest(path / name) != expected:
            raise ValueError(f"Unverified evidence: {path / name}")


def coverage(rows):
    counts = Counter((row["dataset"], int(row["table"])) for row in rows if row["status"] == "Measured")
    fig, ax = plt.subplots(figsize=(8, 4.7), layout="constrained")
    matrix = [[counts[d, t] for t in range(1, 6)] for d in DATASETS]
    ax.imshow(matrix, cmap="Blues", vmin=0, vmax=6, aspect="auto")
    for i, row in enumerate(matrix):
        for j, n in enumerate(row):
            ax.text(j, i, f"{n}/6", ha="center", va="center", color="white" if n >= 4 else "#202A34")
    ax.set(xticks=range(5), xticklabels=[f"T{i}" for i in range(1, 6)],
           yticks=range(len(DATASETS)), yticklabels=DATASETS, title="Verified coverage by dataset and protocol")
    return fig


def compression(rows):
    measured = [r for r in rows if r["status"] == "Measured"]
    groups = dict.fromkeys((r["dataset"], r["architecture"]) for r in measured if r["table"] != "1")
    fig, (accuracy, size) = plt.subplots(1, 2, figsize=(11, 4.6), layout="constrained")
    for k, (dataset, model) in enumerate(groups):
        points = {int(r["table"]): r for r in measured if (r["dataset"], r["architecture"]) == (dataset, model)}
        for ax, metric, scale in ((accuracy, "official_test_accuracy", 100),
                                  (size, "serialized_weights_bytes", 2**-20)):
            values = [float(points[t][metric])*scale if t in points else float("nan") for t in range(1, 6)]
            ax.plot(range(1, 6), values, marker=MARKERS[k % len(MARKERS)],
                    color=COLORS[k % len(COLORS)], label=f"{dataset} / {model}")
    accuracy.set(ylabel="Held-out test accuracy (%)", ylim=(0, 104))
    size.set(ylabel="Serialized weights (MiB)", yscale="log")
    for ax in (accuracy, size):
        ax.set(xticks=range(1, 6), xticklabels=[f"T{i}" for i in range(1, 6)], xlabel="Protocol")
        ax.grid(alpha=.2)
    fig.legend(*accuracy.get_legend_handles_labels(), loc="outside lower center", ncols=3, frameon=False)
    return fig


def validation_curves(bundle, rows):
    names = {r["evidence"].removesuffix("-result.json"): (r["dataset"], r["architecture"])
             for r in rows if r["status"] == "Measured" and r["table"] == "1"
             and r["evidence"].endswith("-result.json")}
    files = [(bundle / f"{stem}-metrics.csv", label) for stem, label in names.items()]
    groups = list(dict.fromkeys(dataset for path, (dataset, _) in files if path.is_file()))
    if not groups:
        return None
    fig, axes = plt.subplots(len(groups), 1, figsize=(8, 2.8*len(groups)), squeeze=False, layout="constrained")
    for ax, dataset in zip(axes.flat, groups):
        for i, (path, (_, model)) in enumerate((p, label) for p, label in files if p.is_file() and label[0] == dataset):
            history = [r for r in read_csv(path) if r["phase"] == "validation"]
            ax.plot([int(r["epoch"]) for r in history], [100*float(r["accuracy"]) for r in history],
                    label=model, color=COLORS[i % len(COLORS)])
        ax.set(title=dataset, ylabel="Validation accuracy (%)", xlabel="Epoch")
        ax.grid(alpha=.2)
        ax.legend(frameon=False, ncols=3)
    return fig


def sensitivity(layer_bundle):
    verify_bundle(layer_bundle)
    rows = read_csv(layer_bundle / "layers.csv")
    fig, ax = plt.subplots(figsize=(9, 3.7), layout="constrained")
    values = [float(r["validation_accuracy_impact_pp"]) for r in rows]
    ax.bar(range(len(rows)), values, color=[COLORS[1] if x < 0 else COLORS[0] for x in values])
    ax.set(xticks=range(len(rows)), xticklabels=[r["layer"].split(".")[-1] for r in rows],
           xlabel="MobileNetV2 expansion block", ylabel="Validation accuracy change (pp)",
           title="MNIST sensitivity to pruning 20% of one block at a time")
    ax.axhline(0, color="#202A34", lw=.7)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("bundle", "layers", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    verify_bundle(args.bundle)
    rows = read_csv(args.bundle / "all-datasets-five-tables.csv")
    expected = {(dataset, str(i), model) for dataset in DATASETS
                for i in range(1, len(TABLES)+1) for model in MODELS}
    if len(rows) != len(expected) or {(r["dataset"], r["table"], r["architecture"]) for r in rows} != expected:
        raise ValueError("Incomplete five-table grid")
    args.output.mkdir(parents=True, exist_ok=False)
    plots = {
        "coverage": coverage(rows),
        "accuracy-and-weights": compression(rows),
        "validation-curves": validation_curves(args.bundle, rows),
        "mnist-layer-sensitivity": sensitivity(args.layers),
    }
    with PdfPages(args.output / "figures.pdf", metadata={"Title": "Verified CNN benchmark figures"}) as pdf:
        for name, fig in plots.items():
            if fig is None:
                continue
            fig.savefig(args.output / f"{name}.png", dpi=220)
            pdf.savefig(fig)
            plt.close(fig)
    checksums = {p.name: digest(p) for p in sorted(args.output.iterdir())}
    (args.output / "checksums.json").write_text(json.dumps(checksums, indent=2)+"\n", encoding="utf-8")


if __name__ == "__main__":
    main()
