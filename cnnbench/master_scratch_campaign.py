"""Resume outstanding five-table runs from verified checkpoints."""
import argparse
import csv
import json
import os
from pathlib import Path
import subprocess
import sys

from .five_table_report import MODELS, SCRATCH_DATASETS, collected_baselines, digest
from .manifest import ARCHITECTURES
from .master_baseline_queue import verify, write_json

PROTOCOLS = {2: (30, "fp32"), 3: (30, "int8"), 4: (50, "int8"), 5: (35, "mixed_int8")}
MODEL_KEYS = dict(zip(MODELS, ARCHITECTURES))


def pending_groups(path, datasets):
    groups = {}
    with path.open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            if row["dataset"] in datasets and row["status"] == "Pending":
                key = datasets[row["dataset"]], MODEL_KEYS[row["architecture"]]
                groups.setdefault(key, set()).add(int(row["table"]))
    return groups


def baseline_index(paths):
    index = {}
    for path in paths:
        if (path / "checksums.json").is_file():
            config = json.loads((path / "config.json").read_text(encoding="utf-8"))
            key = config["dataset"], config["model"]
            if key in index and digest(index[key] / "checksums.json") != digest(path / "checksums.json"):
                raise ValueError(f"Multiple verified baseline candidates for {key}")
            index[key] = path
    return index


def archive_partial(path):
    if path.exists():
        for attempt in range(1, 1000):
            destination = path.with_name(f"{path.name}.attempt-{attempt}")
            if not destination.exists():
                path.rename(destination)
                return
        raise ValueError(f"No archive slot for {path}")


def checked_compression(path, parent):
    if not (path / "checksums.json").is_file():
        return False
    checks = json.loads((path / "checksums.json").read_text(encoding="utf-8"))
    result = json.loads((path / "result.json").read_text(encoding="utf-8"))
    return ({"result.json", "weights.pt"}.issubset(checks)
            and result["status"] == "completed"
            and result["source_checksums_sha256"] == digest(parent / "checksums.json")
            and all(Path(name).name == name and digest(path / name) == value
                    for name, value in checks.items()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("published", "work", "cloud", "data"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--baseline", action="append", type=Path, default=[])
    parser.add_argument("--existing-compression", action="append", type=Path, default=[])
    parser.add_argument("--dataset", choices=SCRATCH_DATASETS, action="append")
    parser.add_argument("--architecture", choices=ARCHITECTURES, action="append")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--cuda-python", required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--plan", action="store_true")
    args = parser.parse_args()
    selected = {label: name for name, label in SCRATCH_DATASETS.items()
                if not args.dataset or name in args.dataset}
    groups = pending_groups(args.published, selected)
    if args.architecture:
        groups = {key: tables for key, tables in groups.items() if key[1] in args.architecture}
    if args.plan:
        print(json.dumps({f"{data}--{model}": sorted(tables)
                          for (data, model), tables in groups.items()}, indent=2))
        return

    args.work.mkdir(parents=True, exist_ok=True)
    state_file = args.work / "status.json"
    state = json.loads(state_file.read_text()) if state_file.exists() else {}
    local = args.work / "baselines"
    variants = args.work / "compression"

    def run(key, python, module, *params):
        state[key] = "running"
        write_json(state_file, state)
        with (args.work / f"{key}.log").open("a", encoding="utf-8") as log:
            return subprocess.run([python, "-u", "-m", module, *map(str, params)],
                                  stdout=log, stderr=subprocess.STDOUT,
                                  env={**os.environ, "OMP_NUM_THREADS": "3",
                                       "MKL_NUM_THREADS": "3"}).returncode == 0

    for (data, model), tables in groups.items():
        name = f"{data}--{model}"
        cloud_state_file = args.cloud / "dispatch-status.json"
        cloud_state = json.loads(cloud_state_file.read_text()) if cloud_state_file.exists() else {}
        cloud_slug = f"cnn-master-{data.replace('_', '-')}"
        parents = baseline_index([*args.baseline, *collected_baselines(args.cloud),
                                  *local.glob("*/baseline")])
        parent = parents.get((data, model))
        if parent is None:
            if cloud_state.get(cloud_slug) in {"queued", "running", "complete"}:
                state[name] = "awaiting_cloud_baseline"
                write_json(state_file, state)
                continue
            parent = local / name / "baseline"
            ok = run(name, args.cuda_python, "cnnbench.baseline", "--model", model, "--dataset", data,
                     "--device", args.device, "--data", args.data, "--download", "--output", parent,
                     "--epochs", 20, "--seed", 3407, "--image-size", 32, "--batch-size", 128,
                     "--lr", 0.001, "--revision", args.revision)
            if not ok:
                state[name] = "failed"
                write_json(state_file, state)
                continue
        verify(parent)
        state[name] = "verified"
        write_json(state_file, state)
        for table in sorted(tables - {1}):
            ratio, precision = PROTOCOLS[table]
            key = f"{data}-{model}-{ratio}-{precision}"
            path = variants / key
            if any(checked_compression(root / key, parent) for root in args.existing_compression):
                state[key] = "verified"
                write_json(state_file, state)
                continue
            if not checked_compression(path, parent):
                archive_partial(path)
                if precision == "mixed_int8" and model == "mobilenet_v2":
                    layers = args.work / "sensitivity" / name
                    if not (layers / "checksums.json").is_file():
                        archive_partial(layers)
                        if not run(f"{name}-sensitivity", sys.executable, "cnnbench.layer_results",
                                   parent, args.data, layers, "--revision", args.revision, "--threads", 3):
                            state[key] = "failed"
                            write_json(state_file, state)
                            continue
                    run(key, sys.executable, "cnnbench.guided_mixed", parent, layers, args.data, path,
                        "--revision", args.revision)
                elif precision == "mixed_int8":
                    run(key, sys.executable, "cnnbench.master_guided", parent, args.data, path,
                        "--revision", args.revision, "--batch-size", 128)
                else:
                    run(key, sys.executable, "cnnbench.compression_run", "--baseline", parent, "--output", path,
                        "--revision", args.revision, "--data", args.data, "--download", "--device", "cpu",
                        "--method", "structured", "--fraction", ratio / 100, "--precision", precision,
                        "--finetune-epochs", 0, "--seed", 3407, "--batch-size", 128, "--lr", 0.001,
                        "--distillation-weight", 0)
            state[key] = "verified" if checked_compression(path, parent) else "failed"
            write_json(state_file, state)


if __name__ == "__main__":
    main()
