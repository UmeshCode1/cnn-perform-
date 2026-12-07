"""Publish an executed results notebook from a verified baseline artifact bundle."""
import argparse
import json
import platform
from pathlib import Path
from shutil import copyfile

from .baseline import hashes, write_json
from .report_baseline import report


def cpu_profile(source, output, data_root, threads):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    import torch

    from .inference import benchmark
    from .registry import CLASSES, load_splits, model_for, split_digest

    config = json.loads((source / "config.json").read_text(encoding="utf-8"))
    (_, validation, _), indices = load_splits(config["dataset"], data_root,
                                              config["image_size"], download=False)
    if split_digest(indices) != config["split_sha256"]:
        raise ValueError("Profiling inputs do not match the recorded split")
    torch.set_num_threads(threads)
    model = model_for(config["model"], CLASSES[config["dataset"]]).eval()
    model.load_state_dict(torch.load(source / "weights.pt", map_location="cpu", weights_only=True))
    images, _ = validation[0]
    metrics = benchmark(model, images.unsqueeze(0), warmups=20, repeats=100)
    provenance = dict(device="cpu", processor=platform.processor(), torch=str(torch.__version__),
                      platform=platform.platform(), threads=threads, precision="fp32",
                      source_revision=config["revision"], split_sha256=config["split_sha256"],
                      validation_indices=[indices["validation"][0]])
    write_json(output / "cpu-inference.json", {**provenance, **metrics})
    table = (
        "\n## CPU inference profiling\n\n"
        f"Batch size 1, {threads} PyTorch threads, 20 warm-ups and 100 timed calls. "
        "Inputs were prepared before timing.\n\n"
        "| Median latency (ms) | p95 latency (ms) | Throughput (images/s) |\n"
        "|---:|---:|---:|\n"
        f"| {metrics['median_batch_latency_s'] * 1000:.3f} | "
        f"{metrics['p95_batch_latency_s'] * 1000:.3f} | {metrics['images_per_second']:.2f} |\n"
        "\n![CPU inference latency distribution](cpu-latency.png)\n"
    )
    summary = output / "results.md"
    summary.write_text(summary.read_text(encoding="utf-8") + table, encoding="utf-8")
    fig, axis = plt.subplots(figsize=(6, 3.5), layout="constrained")
    axis.hist([sample * 1000 for sample in metrics["raw_batch_latency_s"]],
              bins="auto", color="#0369a1")
    axis.set(xlabel="Batch latency (ms)", ylabel="Timed calls")
    fig.savefig(output / "cpu-latency.png", dpi=300)
    fig.savefig(output / "cpu-latency.svg")
    plt.close(fig)


def export(source, output, label, *, cpu_data=None, threads=4):
    from nbclient import NotebookClient
    from nbformat import v4, validate, write

    report(source, output)
    if cpu_data is not None:
        cpu_profile(source, output, cpu_data, threads)
    for name in ("config.json", "result.json"):
        copyfile(source / name, output / name)
    original = json.loads((source / "checksums.json").read_text(encoding="utf-8"))
    write_json(output / "source-checksums.json", original)
    notebook = v4.new_notebook(cells=[
        v4.new_markdown_cell(
            f"# {label}\n\n"
            "This notebook displays outputs from a completed training run. "
            "The training configuration, raw metrics and original artifact checksums "
            "are available beside it. Rerunning the cells reproduces the display."
        ),
        v4.new_code_cell(
            "import json, re\n"
            "from pathlib import Path\n"
            "from IPython.display import Image, Markdown, display\n\n"
            "root = Path.cwd()\n"
            "config = json.loads((root / 'config.json').read_text(encoding='utf-8'))\n"
            "result = json.loads((root / 'result.json').read_text(encoding='utf-8'))\n"
            "assert result['status'] == 'completed'\n"
            "summary = (root / 'results.md').read_text(encoding='utf-8')\n"
            "display(Markdown(re.sub(r'^!\\[.*$', '', summary, flags=re.MULTILINE)))"
        ),
        v4.new_code_cell(
            "for name in ('learning-curves', 'resources', 'cpu-latency'):\n"
            "    image = root / f'{name}.png'\n"
            "    if image.exists():\n"
            "        display(Image(filename=str(image)))"
        ),
    ], metadata={"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}})
    NotebookClient(notebook, timeout=120, resources={"metadata": {"path": str(output.resolve())}}).execute()
    validate(notebook)
    write(notebook, output / "executed-results.ipynb")
    write_json(output / "checksums.json", hashes(output))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--label", required=True)
    parser.add_argument("--cpu-data", type=Path, help="Optionally profile the checkpoint on the local CPU")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive")
    export(args.source, args.output, args.label, cpu_data=args.cpu_data, threads=args.threads)


if __name__ == "__main__":
    main()
