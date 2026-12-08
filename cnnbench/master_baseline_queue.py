"""Run missing scratch baselines sequentially with resumable artifacts."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

from .baseline import write_json
from .kaggle_runner import verify
from .manifest import ARCHITECTURES, DATASETS

COMPLETED = {("cifar10", "mobilenet_v2"), ("cifar10", "resnet18"), ("mnist", "simple_cnn")}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--existing-data", type=Path, required=True)
    p.add_argument("--revision", required=True)
    p.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    state = args.output / "queue.json"
    statuses = json.loads(state.read_text()) if state.exists() else {}
    for dataset in DATASETS:
        for architecture in ARCHITECTURES:
            if (dataset, architecture) in COMPLETED:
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
