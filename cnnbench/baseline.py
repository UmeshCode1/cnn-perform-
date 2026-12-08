"""Train and evaluate a baseline with epoch-boundary recovery."""
import argparse
import csv
from copy import copy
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


def apply_transfer_preprocessing(splits, image_size):
    from torchvision import transforms
    from torchvision.models import MobileNet_V2_Weights

    weights = MobileNet_V2_Weights.IMAGENET1K_V2
    reference = weights.transforms()
    normalize = [transforms.Resize((image_size, image_size), antialias=True),
                 transforms.ToTensor(), transforms.Normalize(reference.mean, reference.std)]
    train, validation, test = splits
    train.dataset = copy(train.dataset)
    train.dataset.transform = transforms.Compose([
        transforms.RandomCrop(32, padding=4, padding_mode="reflect"),
        transforms.RandomHorizontalFlip(), *normalize,
    ])
    validation.dataset.transform = test.transform = transforms.Compose(normalize)


def transfer_recipe(splits, image_size):
    from torchvision.models import MobileNet_V2_Weights, mobilenet_v2

    apply_transfer_preprocessing(splits, image_size)
    weights = MobileNet_V2_Weights.IMAGENET1K_V2
    model = mobilenet_v2(weights=weights)
    model.classifier[-1] = nn.Linear(model.last_channel, 10)
    return model, weights.url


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
    recipe = getattr(args, "recipe", "scratch")
    config = {k: v for k, v in vars(args).items()
              if k not in {"data", "output", "download", "recipe", "session_epochs"}}
    config.update(split_sha256=split_digest(indices), python=platform.python_version(),
                  platform=platform.platform(), torch=str(torch.__version__),
                  torchvision=torchvision.__version__, cuda=torch.version.cuda,
                  gpu=(torch.cuda.get_device_name(device) if device.type == "cuda" else None))
    if recipe == "imagenet-transfer":
        if (args.model, args.dataset) != ("mobilenet_v2", "cifar10"):
            raise ValueError("The transfer recipe is defined for MobileNetV2 CIFAR-10")
        model, weights_url = transfer_recipe(splits, args.image_size)
        config.update(recipe=recipe, initialization="IMAGENET1K_V2", weights_url=weights_url,
                      schedule="cosine", checkpoint_selection="maximum validation accuracy",
                      augmentation="reflect-padded random crop and horizontal flip")
    else:
        model = model_for(args.model, CLASSES[args.dataset])
    model = model.to(device)
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    scheduler = (torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs)
                 if recipe == "imagenet-transfer" else None)
    best = None
    history = []
    if checkpoint.exists():
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if config != state["config"]:
            raise ValueError("Checkpoint configuration or environment differs")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        history = state["history"]
        if scheduler is not None:
            scheduler.load_state_dict(state["scheduler"])
            best = state["best"]
        torch.set_rng_state(state["cpu_rng"])
        if device.type == "cuda":
            torch.cuda.set_rng_state(state["cuda_rng"], device)
    write_json(output / "config.json", config)
    write_json(output / "splits.json", indices)
    train, validation, test = splits
    val_loader = DataLoader(validation, batch_size=args.batch_size)
    session_epochs = getattr(args, "session_epochs", None)
    end_epoch = min(len(history) + session_epochs, args.epochs) if session_epochs else args.epochs
    for epoch in range(len(history), end_epoch):
        sampler_rng = torch.Generator().manual_seed(args.seed + epoch)
        loader = DataLoader(train, batch_size=args.batch_size, shuffle=True,
                            generator=sampler_rng, drop_last=len(train) % args.batch_size == 1)
        trained = phase(device, lambda: epoch_pass(model, loader, device, loss_fn, optimizer))
        validated = phase(device, lambda: epoch_pass(model, val_loader, device, loss_fn))
        history.append(dict(epoch=epoch + 1, train=trained, validation=validated))
        if scheduler is not None:
            scheduler.step()
            if best is None or validated["accuracy"] > best["accuracy"]:
                best = dict(accuracy=validated["accuracy"], epoch=epoch + 1,
                            model={k: v.detach().cpu().clone() for k, v in model.state_dict().items()})
        temp = checkpoint.with_suffix(".tmp")
        torch.save(dict(config=config, model=model.state_dict(), optimizer=optimizer.state_dict(),
                        history=history, cpu_rng=torch.get_rng_state(), best=best,
                        scheduler=scheduler.state_dict() if scheduler is not None else None,
                        cuda_rng=torch.cuda.get_rng_state(device) if device.type == "cuda" else None),
                   temp)
        temp.replace(checkpoint)
        print(json.dumps(history[-1]), flush=True)
    if end_epoch < args.epochs:
        print(f"Checkpoint saved after {end_epoch}/{args.epochs} epochs.", flush=True)
        return
    if best is not None:
        model.load_state_dict(best["model"])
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
        "test_checkpoint_epoch": best["epoch"] if best is not None else args.epochs,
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
    parser.add_argument("--session-epochs", type=int, help="Checkpoint after this many additional epochs")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--image-size", type=int, required=True)
    parser.add_argument("--batch-size", type=int, required=True)
    parser.add_argument("--lr", type=float, required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--recipe", choices=("scratch", "imagenet-transfer"), default="scratch")
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args()
    if args.session_epochs is not None and args.session_epochs < 1:
        parser.error("--session-epochs must be positive")
    run(args)


if __name__ == "__main__":
    main()
