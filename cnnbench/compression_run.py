"""Execute one compression configuration against a verified parent checkpoint."""
import argparse
from copy import deepcopy
import hashlib
import json
from math import isfinite
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader

from .baseline import apply_transfer_preprocessing, epoch_pass, hashes, phase, write_json
from .compression import STRUCTURED_ARCHITECTURES, materialize_masks, prune_registered_channels, unstructured
from .inference import UnsupportedPrecision, benchmark, prepare_precision
from .kaggle_runner import verify
from .registry import CLASSES, load_splits, model_for, split_digest


def finetune_pass(model, loader, device, optimizer, teacher, weight, temperature):
    model.train()
    count = 0
    total = torch.zeros((), device=device)
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device).flatten().long()
        optimizer.zero_grad(set_to_none=True)
        logits = model(images)
        loss = F.cross_entropy(logits, labels)
        if teacher is not None:
            with torch.no_grad():
                targets = F.softmax(teacher(images) / temperature, dim=1)
            soft = F.kl_div(F.log_softmax(logits / temperature, dim=1), targets,
                            reduction="batchmean") * temperature**2
            loss = (1 - weight) * loss + weight * soft
        loss.backward()
        optimizer.step()
        count += len(images)
        total += loss.detach() * len(images)
    return dict(examples=count, loss=(total / count).item())


def run(args):
    baseline = Path(args.baseline)
    verify(baseline)
    source = json.loads((baseline / "config.json").read_text(encoding="utf-8"))
    architecture, dataset = source["model"], source["dataset"]
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")
    torch.manual_seed(args.seed)
    image_size = source["image_size"]
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    record = {
        "source_revision": args.revision,
        "source_baseline_revision": source["revision"],
        "source_recipe": source.get("recipe", "scratch"),
        "input_size": image_size,
        "split_sha256": source["split_sha256"],
        "cpu_threads": torch.get_num_threads() if device.type == "cpu" else None,
        "architecture": architecture,
        "dataset": dataset,
        "source_checksums_sha256": hashlib.sha256((baseline / "checksums.json").read_bytes()).hexdigest(),
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "configuration": vars(args),
        "whole_device_energy_j": None,
    }
    if args.method == "structured" and architecture not in STRUCTURED_ARCHITECTURES:
        record.update(status="unsupported", reason=f"No dependency-aware channel adapter for {architecture}")
        write_json(output / "result.json", record)
        write_json(output / "checksums.json", hashes(output))
        return
    if args.precision == "int4" or (args.precision == "fp16" and device.type != "cuda") or (
            args.precision == "int8" and device.type != "cpu"):
        record.update(status="unsupported", reason=f"{args.precision} backend unavailable on {device}")
        write_json(output / "result.json", record)
        write_json(output / "checksums.json", hashes(output))
        return
    (train, validation, test), indices = load_splits(dataset, args.data, image_size,
                                                   download=args.download)
    if split_digest(indices) != source["split_sha256"]:
        raise ValueError("Compression and baseline split digests differ")

    if source.get("recipe") == "imagenet-transfer":
        apply_transfer_preprocessing((train, validation, test), image_size)

    teacher = model_for(architecture, CLASSES[dataset]).to(device)
    teacher.load_state_dict(torch.load(baseline / "weights.pt", map_location="cpu", weights_only=True))
    teacher.eval()

    def prune():
        nonlocal variant, masks
        if args.method == "structured":
            variant, masks, achieved = prune_registered_channels(teacher, architecture, args.fraction)
        else:
            variant = deepcopy(teacher)
            masks, achieved = (unstructured(variant, args.fraction)
                               if args.method == "unstructured" else ([], 0.0))
        return {"achieved_fraction": achieved,
                "parameters": sum(p.numel() for p in variant.parameters())}

    variant, masks = None, []
    record["pruning"] = phase(device, prune)
    optimizer = torch.optim.AdamW(variant.parameters(), lr=args.lr)
    teacher_signal = teacher if args.distillation_weight > 0 else None
    record["fine_tuning"] = []
    for epoch in range(args.finetune_epochs):
        loader = DataLoader(train, batch_size=args.batch_size, shuffle=True,
                            generator=torch.Generator().manual_seed(args.seed + epoch),
                            drop_last=len(train) % args.batch_size == 1)
        record["fine_tuning"].append(phase(device, lambda: finetune_pass(
            variant, loader, device, optimizer, teacher_signal,
            args.distillation_weight, args.temperature)))
    del teacher_signal, teacher, optimizer

    def convert():
        nonlocal variant
        materialize_masks(masks)
        calibration = []
        if args.precision == "int8":
            loader = DataLoader(validation, batch_size=args.batch_size)
            for images, _ in loader:
                calibration.append(images)
                if len(calibration) == args.calibration_batches:
                    break
        variant = prepare_precision(variant, args.precision, device, calibration)
        return {"calibration_examples": sum(len(batch) for batch in calibration),
                "quantized_convolution_modules": sum(
                    ".quantized." in type(module).__module__ and "Conv" in type(module).__name__
                    for module in variant.modules())}

    try:
        record["precision_conversion"] = phase(device, convert)
    except UnsupportedPrecision as error:
        record.update(status="unsupported", reason=str(error))
    else:
        input_dtype = torch.float16 if args.precision == "fp16" else torch.float32
        test_loader = DataLoader(test, batch_size=args.batch_size)
        record["test"] = phase(device, lambda: epoch_pass(
            variant, ((images.to(input_dtype), labels) for images, labels in test_loader),
            device, nn.CrossEntropyLoss()))
        images = next(iter(DataLoader(validation, batch_size=args.inference_batch_size)))[0]
        images = images.to(device, input_dtype)
        record["inference"] = benchmark(variant, images, warmups=args.warmups, repeats=args.repeats)
        torch.save(variant.state_dict(), output / "weights.pt")
        record.update(status="completed", serialized_weights_bytes=(output / "weights.pt").stat().st_size)
    write_json(output / "result.json", record)
    write_json(output / "checksums.json", hashes(output))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--data", default="data")
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--device", choices=("cpu", "cuda"), required=True)
    parser.add_argument("--method", choices=("structured", "unstructured", "none"), required=True)
    parser.add_argument("--fraction", type=float, choices=(0.0, 0.1, 0.2, 0.3, 0.4, 0.5), required=True)
    parser.add_argument("--precision", choices=("fp32", "fp16", "int8", "int4"), required=True)
    parser.add_argument("--finetune-epochs", type=int, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--batch-size", type=int, required=True)
    parser.add_argument("--lr", type=float, required=True)
    parser.add_argument("--distillation-weight", type=float, required=True)
    parser.add_argument("--temperature", type=float, default=2)
    parser.add_argument("--calibration-batches", type=int, default=16)
    parser.add_argument("--inference-batch-size", type=int, default=1)
    parser.add_argument("--warmups", type=int, default=20)
    parser.add_argument("--repeats", type=int, default=100)
    args = parser.parse_args()
    if (args.method == "none") != (args.fraction == 0):
        parser.error("Use a zero fraction only with the no-pruning control")
    if (args.finetune_epochs < 0 or args.batch_size < 2 or args.inference_batch_size < 1
            or args.calibration_batches < 1 or args.warmups < 1 or args.repeats < 2
            or not isfinite(args.lr) or args.lr <= 0
            or not 0 <= args.distillation_weight <= 1
            or not isfinite(args.temperature) or args.temperature <= 0):
        parser.error("Invalid fine-tuning or inference parameters")
    run(args)


if __name__ == "__main__":
    main()
