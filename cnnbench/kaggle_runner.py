"""Package a private Kaggle GPU baseline, submit it, and retrieve verified output."""
import argparse
import json
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from .baseline import hashes, write_json


def kaggle(*args):
    completed = subprocess.run(["kaggle", "kernels", *args],
                               check=True, text=True, stdout=subprocess.PIPE)
    print(completed.stdout, end="", flush=True)
    return completed.stdout


def prepare(folder, kernel, revision, epochs, seed, image_size, batch_size, lr):
    folder.mkdir(parents=True, exist_ok=False)
    package = Path(__file__).resolve().parent
    files = {p.name: p.read_text(encoding="utf-8")
             for p in (package / filename for filename in
                       ("__init__.py", "baseline.py", "manifest.py", "registry.py", "telemetry.py"))}
    command = ["-m", "cnnbench.baseline", "--revision", revision, "--epochs", str(epochs),
               "--seed", str(seed), "--image-size", str(image_size), "--batch-size",
               str(batch_size), "--lr", str(lr), "--data", "/kaggle/temp/cnn-data",
               "--output", "/kaggle/working/baseline", "--download"]
    code = (
        "import subprocess, sys\nfrom pathlib import Path\n"
        "root = Path('/kaggle/temp/cnn-source')\n"
        "(root / 'cnnbench').mkdir(parents=True, exist_ok=True)\n"
        f"files = {files!r}\n"
        "for name, source in files.items():\n"
        "    (root / 'cnnbench' / name).write_text(source, encoding='utf-8')\n"
        f"command = {command!r}\n"
        "with Path('/kaggle/working/execution.log').open('w') as log:\n"
        "    result = subprocess.run([sys.executable, *command], cwd=root,\n"
        "                            stdout=log, stderr=subprocess.STDOUT)\n"
        "print(Path('/kaggle/working/execution.log').read_text())\n"
        "result.check_returncode()\n"
    )
    write_json(folder / "pilot.ipynb", {
        "nbformat": 4, "nbformat_minor": 4, "metadata": {
            "kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}},
        "cells": [{"cell_type": "code", "execution_count": None, "metadata": {},
                   "outputs": [], "source": code.splitlines(keepends=True)}],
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
                args.image_size, args.batch_size, args.lr)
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
