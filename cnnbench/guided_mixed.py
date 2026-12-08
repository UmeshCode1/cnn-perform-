"""Measure the 35% sensitivity-guided FP32/static INT8 protocol."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import torch
from torch import nn
from torch.ao.quantization import get_default_qconfig_mapping
from torch.ao.quantization.quantize_fx import convert_fx, prepare_fx
from torch.utils.data import DataLoader

from .baseline import apply_transfer_preprocessing, epoch_pass, hashes, write_json
from .compression import apply_channel_plan
from .inference import benchmark
from .kaggle_runner import verify
from .registry import CLASSES, load_splits, model_for, split_digest


def run(source, layers, data, output, revision):
    verify(source)
    expected = json.loads((layers / "checksums.json").read_text())
    if hashes(layers) != expected:
        raise ValueError("Layer evidence checksum mismatch")
    config = json.loads((source / "config.json").read_text())
    if config["model"] != "mobilenet_v2":
        raise ValueError("Expected a verified MobileNetV2 checkpoint")
    dataset = config["dataset"]
    protocol = json.loads((layers / "protocol.json").read_text())
    if protocol["parent"] != hashes(source) or config["split_sha256"] != protocol["split_sha256"]:
        raise ValueError("Layer analysis belongs to a different checkpoint or split")
    splits, indices = load_splits(dataset, data, config["image_size"], download=False)
    if split_digest(indices) != config["split_sha256"]:
        raise ValueError("Dataset split mismatch")
    if config.get("recipe") == "imagenet-transfer":
        apply_transfer_preprocessing(splits, config["image_size"])
        # Calibration uses deterministic training-image transforms rather than augmentations.
        splits[0].dataset.transform = splits[1].dataset.transform
    train, validation, test = splits
    with (layers / "layers.csv").open(newline="") as stream:
        ordered = sorted(csv.DictReader(stream), key=lambda r: float(r["sensitivity_pp"]))
    widths = {r["layer"]: int(r["original_channels"]) for r in ordered}
    remaining = round(sum(widths.values()) * 0.35)
    plan = {}
    for name, width in widths.items():
        removed = min(remaining, width // 2)
        plan[name] = removed / width
        remaining -= removed
    assert remaining == 0
    keep_fp32 = [r["layer"] for r in ordered[-4:]]
    torch.set_num_threads(4)
    cpu = torch.device("cpu")
    parent = model_for("mobilenet_v2", CLASSES[dataset]).eval()
    parent.load_state_dict(torch.load(source / "weights.pt", map_location=cpu, weights_only=True))
    model, pruning = apply_channel_plan(parent, plan)
    engine = next((e for e in ("x86", "fbgemm", "onednn")
                   if e in torch.backends.quantized.supported_engines), None)
    if engine is None:
        raise RuntimeError("No validated CPU quantization backend")
    torch.backends.quantized.engine = engine
    mapping = get_default_qconfig_mapping(engine)
    for name in keep_fp32:
        mapping.set_module_name(name, None)
    loader = DataLoader(train, batch_size=128)
    first = next(iter(loader))[0]
    prepared = prepare_fx(model, mapping, (first,))
    with torch.inference_mode():
        for step, (images, _) in enumerate(loader):
            if step == 16:
                break
            prepared(images)
    mixed = convert_fx(prepared)
    convs = {name: type(module).__module__+"."+type(module).__name__
             for name, module in mixed.named_modules() if "Conv" in type(module).__name__}
    quantized = [name for name, kind in convs.items() if ".quantized." in kind]
    floating = [name for name in convs if name not in quantized]
    if not quantized or not all(any(name.startswith(block+".") for name in floating) for block in keep_fp32):
        raise ValueError("Converted graph does not implement the intended mixed precision")
    # The held-out dataset is evaluated once after the assignment is frozen.
    measured = epoch_pass(mixed, DataLoader(test, batch_size=128), cpu, nn.CrossEntropyLoss())
    timing = benchmark(mixed, validation[0][0].unsqueeze(0), warmups=20, repeats=100)
    output.mkdir(parents=True, exist_ok=False)
    torch.save(mixed.state_dict(), output / "weights.pt")
    write_json(output / "result.json", dict(
        status="completed", architecture="mobilenet_v2", dataset=dataset, test=measured,
        source_recipe=config.get("recipe", "scratch"), input_size=config["image_size"],
        configuration=dict(method="sensitivity_guided", fraction=0.35, precision="mixed_int8", finetune_epochs=0),
        source_checksums_sha256=hashlib.sha256((source/"checksums.json").read_bytes()).hexdigest(),
        layer_checksums=expected, source_revision=revision, split_sha256=config["split_sha256"],
        pruning=pruning, inference=timing, serialized_weights_bytes=(output/"weights.pt").stat().st_size,
        fp32_blocks=keep_fp32, convolution_modules=convs, quantized_conv_count=len(quantized),
        floating_conv_count=len(floating), engine=engine, torch=str(torch.__version__),
        calibration=dict(split="training", examples=2048), whole_device_power_w=None))
    write_json(output / "checksums.json", hashes(output))
    print(f"Test accuracy: {measured['accuracy']:.2%}; conv modules: {len(quantized)} INT8, {len(floating)} FP32")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "layers", "data", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--revision", required=True)
    args = parser.parse_args()
    run(args.source, args.layers, args.data, args.output, args.revision)
