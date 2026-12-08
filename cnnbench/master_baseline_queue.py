"""Run missing scratch baselines sequentially with resumable artifacts."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

from .manifest import ARCHITECTURES, DATASETS

COMPLETED = {("cifar10", "mobilenet_v2"), ("cifar10", "resnet18"), ("mnist", "simple_cnn")}


def write_json(path, data):
    staged = path.with_suffix(".tmp")
    staged.write_text(json.dumps(data, indent=2), encoding="utf-8")
    staged.replace(path)


def verify(folder):
    expected = json.loads((folder / "checksums.json").read_text())
    names = {"config.json", "splits.json", "checkpoint.pt", "weights.pt", "result.json", "metrics.csv"}
    if not names.issubset(expected):
        raise ValueError("Baseline artifact manifest is incomplete")
    for name, digest in expected.items():
        with (folder / name).open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
                raise ValueError(f"Checksum mismatch in {folder / name}")
    result = json.loads((folder / "result.json").read_text())
    if result["status"] != "completed" or len(result["history"]) != 20:
        raise ValueError("Baseline training budget is incomplete")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--existing-data", type=Path, required=True)
    p.add_argument("--revision", required=True)
    p.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    p.add_argument("--dataset", choices=DATASETS)
    p.add_argument("--exclude-model", choices=ARCHITECTURES, action="append", default=[])
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    state = args.output / "queue.json"
    statuses = json.loads(state.read_text()) if state.exists() else {}
    for dataset in ((args.dataset,) if args.dataset else DATASETS):
        for architecture in ARCHITECTURES:
            if (dataset, architecture) in COMPLETED or architecture in args.exclude_model:
                continue
            key = f"{dataset}--{architecture}"
            folder = args.output / key
            if (folder / "checksums.json").is_file():
                verify(folder)
                statuses[key] = {"status": "verified", "artifact": folder.name}
                write_json(state, statuses)
                continue
            if folder.exists() and not (folder / "checkpoint.pt").exists() and any(folder.iterdir()):
                attempt = 1
                while (archive := folder.with_name(f"{folder.name}-interrupted-{attempt}")).exists():
                    attempt += 1
                folder.rename(archive)
            statuses[key] = {"status": "running", "artifact": folder.name}
            write_json(state, statuses)
            data = args.existing_data if dataset in {"cifar10", "mnist"} else args.data
            command = [sys.executable, "-u", "-m", "cnnbench.baseline", "--model", architecture,
                       "--dataset", dataset, "--device", args.device, "--data", str(data),
                       "--output", str(folder), "--epochs", "20", "--seed", "3407",
                       "--image-size", "32", "--batch-size", "128", "--lr", "0.001",
                       "--revision", args.revision, "--download"]
            print(f"Starting {key}", flush=True)
            log_path = args.output / f"{key}.log"
            try:
                with log_path.open("a", encoding="utf-8") as log:
                    outcome = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT,
                                             timeout=7200, env={**os.environ, "PYTHONIOENCODING": "utf-8"})
                if outcome.returncode:
                    raise RuntimeError(f"runner exit {outcome.returncode}")
                verify(folder)
                statuses[key] = {"status": "verified", "artifact": folder.name}
            except (OSError, RuntimeError, ValueError, subprocess.TimeoutExpired) as error:
                statuses[key] = {"status": "failed_or_interrupted", "reason": str(error), "log": log_path.name}
            write_json(state, statuses)
            print(f"{key}: {statuses[key]['status']}", flush=True)


if __name__ == "__main__":
    main()
