"""Train and evaluate a baseline with epoch-boundary recovery."""
import argparse
import csv
import hashlib
import json
import os
import platform
import random
import time
from pathlib import Path

import torch
import torchvision
from torch import nn
from torch.utils.data import DataLoader

from .manifest import ARCHITECTURES, DATASETS
from .registry import CLASSES, load_splits, model_for, split_digest
from .telemetry import gpu_energy_counter


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def write_json(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")
    temp.replace(path)


def epoch_pass(model, loader, device, loss_fn, optimizer=None):
    training = optimizer is not None
    model.train(training)
    count = 0
    sums = torch.zeros(2, device=device, dtype=torch.float64)
    with torch.set_grad_enabled(training):
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device).flatten().long()
            if training:
                optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = loss_fn(logits, labels)
            if training:
                loss.backward()
                optimizer.step()
            count += len(labels)
            sums[0] += loss.detach() * len(labels)
            sums[1] += (logits.argmax(dim=1) == labels).sum()
    loss, accuracy = (sums / count).tolist()
    return {"loss": loss, "accuracy": accuracy, "examples": count}


def phase(device, callback):
    sync(device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    energy_before = gpu_energy_counter(device)
    start = time.perf_counter()
    readings = callback()
    sync(device)
    seconds = time.perf_counter() - start
    energy_after = gpu_energy_counter(device)
    energy = None
    if energy_before is not None and energy_after is not None and energy_after >= energy_before:
        energy = energy_after - energy_before
    return dict(readings, seconds=seconds, gpu_only_energy_j=energy,
                peak_cuda_allocated_bytes=(torch.cuda.max_memory_allocated(device)
                                           if device.type == "cuda" else None))


def hashes(root):
    checksums = {}
    for path in sorted(root.iterdir()):
        if path.is_file() and path.name != "checksums.json":
            with path.open("rb") as stream:
                checksums[path.name] = hashlib.file_digest(stream, "sha256").hexdigest()
    return checksums


def run(args):
    if min(args.epochs, args.image_size, args.batch_size) < 1 or args.lr <= 0:
        raise ValueError("Epochs, image size, batch size and learning rate must be positive")
    if args.image_size < 32 or args.batch_size < 2:
        raise ValueError("Baseline requires image size >= 32 and batch size >= 2")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable in this PyTorch environment")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    device = torch.device(args.device)
    torch.use_deterministic_algorithms(True)
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    checkpoint = output / "checkpoint.pt"
    if (output / "checksums.json").exists():
        raise FileExistsError("This run is finalized")
    if not checkpoint.exists() and any(output.iterdir()):
        raise FileExistsError("Use an empty output directory for a new run")
    splits, indices = load_splits(args.dataset, args.data, args.image_size, download=args.download)
    config = {k: v for k, v in vars(args).items() if k not in {"data", "output", "download"}}
    config.update(split_sha256=split_digest(indices), python=platform.python_version(),
                  platform=platform.platform(), torch=str(torch.__version__),
                  torchvision=torchvision.__version__, cuda=torch.version.cuda,
                  gpu=(torch.cuda.get_device_name(device) if device.type == "cuda" else None))
    model = model_for(args.model, CLASSES[args.dataset]).to(device)
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    history = []
    if checkpoint.exists():
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if config != state["config"]:
            raise ValueError("Checkpoint configuration or environment differs")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        history = state["history"]
        torch.set_rng_state(state["cpu_rng"])
        if device.type == "cuda":
            torch.cuda.set_rng_state(state["cuda_rng"], device)
    write_json(output / "config.json", config)
    write_json(output / "splits.json", indices)
    train, validation, test = splits
    val_loader = DataLoader(validation, batch_size=args.batch_size)
    for epoch in range(len(history), args.epochs):
        sampler_rng = torch.Generator().manual_seed(args.seed + epoch)
        loader = DataLoader(train, batch_size=args.batch_size, shuffle=True,
                            generator=sampler_rng, drop_last=len(train) % args.batch_size == 1)
        trained = phase(device, lambda: epoch_pass(model, loader, device, loss_fn, optimizer))
        validated = phase(device, lambda: epoch_pass(model, val_loader, device, loss_fn))
        history.append(dict(epoch=epoch + 1, train=trained, validation=validated))
        temp = checkpoint.with_suffix(".tmp")
        torch.save(dict(config=config, model=model.state_dict(), optimizer=optimizer.state_dict(),
                        history=history, cpu_rng=torch.get_rng_state(),
                        cuda_rng=torch.cuda.get_rng_state(device) if device.type == "cuda" else None),
                   temp)
        temp.replace(checkpoint)
        print(json.dumps(history[-1]), flush=True)
    test_loader = DataLoader(test, batch_size=args.batch_size)
    tested = phase(device, lambda: epoch_pass(model, test_loader, device, loss_fn))
    torch.save(model.state_dict(), output / "weights.pt")
    rows = [dict(epoch=row["epoch"], phase=stage, **row[stage])
            for row in history for stage in ("train", "validation")]
    rows.append(dict(epoch=args.epochs, phase="test", **tested))
    with (output / "metrics.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    write_json(output / "result.json", {
        "status": "completed", "evidence": "measured", "history": history, "test": tested,
        "serialized_weights_bytes": (output / "weights.pt").stat().st_size,
        "gpu_only_energy_source": "NVML cumulative GPU-device counter; null when unavailable",
        "whole_device_energy_j": {"status": "pending", "value": None},
    })
    write_json(output / "checksums.json", hashes(output))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=ARCHITECTURES, default="mobilenet_v2")
    parser.add_argument("--dataset", choices=DATASETS, default="cifar10")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--data", default="data")
    parser.add_argument("--output", required=True)
    parser.add_argument("--epochs", type=int, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--image-size", type=int, required=True)
    parser.add_argument("--batch-size", type=int, required=True)
    parser.add_argument("--lr", type=float, required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--download", action="store_true")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
