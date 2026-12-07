"""Package a private Kaggle GPU baseline, submit it, and retrieve verified output."""
import argparse
import hashlib
import json
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from .baseline import hashes, write_json
from .manifest import ARCHITECTURES, DATASETS


def kaggle(*args):
    completed = subprocess.run(["kaggle", "kernels", *args],
                               check=True, text=True, stdout=subprocess.PIPE)
    print(completed.stdout, end="", flush=True)
    return completed.stdout


def prepare(folder, kernel, revision, epochs, seed, image_size, batch_size, lr, *,
            model="mobilenet_v2", dataset="cifar10", recipe="scratch"):
    folder.mkdir(parents=True, exist_ok=False)
    package = Path(__file__).resolve().parent
    files = {p.name: p.read_text(encoding="utf-8")
             for p in (package / filename for filename in
                       ("__init__.py", "baseline.py", "manifest.py", "registry.py", "telemetry.py",
                        "kaggle_runner.py", "report_baseline.py"))}
    command = ["-m", "cnnbench.baseline", "--model", model, "--dataset", dataset,
               "--revision", revision, "--epochs", str(epochs),
               "--seed", str(seed), "--image-size", str(image_size), "--batch-size",
               str(batch_size), "--lr", str(lr), "--data", "/kaggle/temp/cnn-data",
               "--output", "/kaggle/working/baseline", "--recipe", recipe, "--download"]
    run_key = hashlib.sha256(json.dumps([files, command], sort_keys=True).encode()).hexdigest()[:12]
    setup = (
        "import os, subprocess, sys\nfrom pathlib import Path\n"
        "from IPython.display import Image, Markdown, display\n"
        "on_kaggle = Path('/kaggle/working').is_dir()\n"
        f"work = Path('/kaggle/working') if on_kaggle else Path('runs/notebook/{run_key}').resolve()\n"
        "scratch = Path('/kaggle/temp') if on_kaggle else work\n"
        "work.mkdir(parents=True, exist_ok=True)\n"
        "root = scratch / 'cnn-source'\n"
        "(root / 'cnnbench').mkdir(parents=True, exist_ok=True)\n"
        f"files = {files!r}\n"
        "for name, source in files.items():\n"
        "    (root / 'cnnbench' / name).write_text(source, encoding='utf-8')\n"
        f"command = {command!r}\n"
        "command[command.index('--data') + 1] = str(scratch / 'cnn-data')\n"
        "command[command.index('--output') + 1] = str(work / 'baseline')\n"
    )
    run = (
        "if not (work / 'baseline' / 'checksums.json').exists():\n"
        "    with (work / 'execution.log').open('a', encoding='utf-8') as log:\n"
        "        with subprocess.Popen([sys.executable, '-u', *command], cwd=root,\n"
        "                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT,\n"
        "                              text=True, encoding='utf-8', errors='replace',\n"
        "                              env={**os.environ, 'PYTHONIOENCODING': 'utf-8'}) as process:\n"
        "            for line in process.stdout:\n"
        "                print(line, end='', flush=True)\n"
        "                log.write(line)\n"
        "                log.flush()\n"
        "            if process.wait():\n"
        "                raise RuntimeError('Baseline failed; see execution.log')\n"
    )
    report = (
        "if not (work / 'report').exists():\n"
        "    subprocess.run([sys.executable, '-m', 'cnnbench.report_baseline',\n"
        "                    str(work / 'baseline'), str(work / 'report')], cwd=root, check=True)\n"
        "summary = (work / 'report' / 'results.md').read_text(encoding='utf-8')\n"
        "display(Markdown(summary.split('![')[0]))\n"
        "for plot in ('learning-curves', 'resources'):\n"
        "    display(Image(filename=str(work / 'report' / f'{plot}.png')))\n"
    )
    intro = (
        f"# {model} on {dataset}\n"
        "Train the FP32 baseline, then generate results from checksum-verified artifacts. "
        "The notebook requires a CUDA-enabled GPU runtime with PyTorch, torchvision and matplotlib. "
        "Enable network access for the dataset download.\n\n"
        f"Source revision: `{revision}`. Epochs: {epochs}. Seed: {seed}. "
        f"Input: {image_size} by {image_size}. Batch size: {batch_size}. "
        f"Learning rate: {lr}. Training recipe: {recipe}.\n\n"
        "The final test split is reserved for evaluation. GPU energy is reported only if its "
        "counter is available. Physical edge readings require a separate device run.\n"
    )
    cells = [{"cell_type": "markdown", "metadata": {}, "source": intro.splitlines(keepends=True)}]
    cells.extend({"cell_type": "code", "execution_count": None, "metadata": {},
                  "outputs": [], "source": code.splitlines(keepends=True)}
                 for code in (setup, run, report))
    write_json(folder / "pilot.ipynb", {
        "nbformat": 4, "nbformat_minor": 4, "metadata": {
            "kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}},
        "cells": cells,
    })
    write_json(folder / "kernel-metadata.json", {
        "id": kernel, "title": kernel.split("/")[1].replace("-", " ").title(),
        "code_file": "pilot.ipynb", "language": "python", "kernel_type": "notebook",
        "is_private": True, "enable_gpu": True, "enable_internet": True,
        "dataset_sources": [], "competition_sources": [], "kernel_sources": [],
    })


def verify(output):
    expected = json.loads((output / "checksums.json").read_text(encoding="utf-8"))
    required = {"config.json", "splits.json", "checkpoint.pt", "weights.pt",
                "result.json", "metrics.csv"}
    if not required.issubset(expected) or expected != hashes(output):
        raise ValueError(f"Missing or mismatched baseline artifacts in {output}")
    result = json.loads((output / "result.json").read_text(encoding="utf-8"))
    if result["status"] != "completed" or not 0 <= result["test"]["accuracy"] <= 1:
        raise ValueError("Invalid test result")
    print(f"Verified {len(expected)} baseline artifacts")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    package = commands.add_parser("prepare")
    package.add_argument("folder", type=Path)
    package.add_argument("kernel")
    package.add_argument("--model", choices=ARCHITECTURES, default="mobilenet_v2")
    package.add_argument("--dataset", choices=DATASETS, default="cifar10")
    package.add_argument("--recipe", choices=("scratch", "imagenet-transfer"), default="scratch")
    package.add_argument("--revision", required=True)
    package.add_argument("--epochs", type=int, required=True)
    package.add_argument("--seed", type=int, required=True)
    package.add_argument("--image-size", type=int, required=True)
    package.add_argument("--batch-size", type=int, required=True)
    package.add_argument("--lr", type=float, required=True)
    launch = commands.add_parser("submit")
    launch.add_argument("folder", type=Path)
    launch.add_argument("--timeout", required=True, type=int)
    monitor = commands.add_parser("collect")
    monitor.add_argument("kernel")
    monitor.add_argument("destination", type=Path)
    monitor.add_argument("--wait-seconds", required=True, type=int)
    args = parser.parse_args()
    if args.command == "prepare":
        if not re.fullmatch(r"[a-z0-9-]+/[a-z0-9-]+", args.kernel):
            parser.error("Expected owner/notebook-slug")
        prepare(args.folder, args.kernel, args.revision, args.epochs, args.seed,
                args.image_size, args.batch_size, args.lr, model=args.model, dataset=args.dataset, recipe=args.recipe)
    elif args.command == "submit":
        kaggle("push", "-p", str(args.folder), "--accelerator", "NvidiaTeslaT4",
               "--timeout", str(args.timeout))
    else:
        deadline = time.monotonic() + args.wait_seconds
        while True:
            status = kaggle("status", args.kernel).upper().strip()
            match = re.search(r"\b(COMPLETE|ERROR|CANCELLED|CANCELED)\b[\W]*$", status)
            if match:
                if match[1] != "COMPLETE":
                    raise RuntimeError(f"Kaggle run ended with {match[1]}")
                break
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("Kaggle run has not reached a terminal state")
            time.sleep(min(30, remaining))
        if args.destination.exists():
            raise FileExistsError(args.destination)
        args.destination.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=args.destination.parent) as temp:
            staging = Path(temp) / "artifacts"
            kaggle("output", args.kernel, "-p", str(staging))
            verify(staging / "baseline")
            staging.rename(args.destination)


if __name__ == "__main__":
    main()
