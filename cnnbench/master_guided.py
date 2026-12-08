"""Execute sensitivity-guided mixed INT8 for registered scratch baselines."""
import argparse
import hashlib
import json
from pathlib import Path

import torch
from torch import nn
from torch.ao.quantization import get_default_qconfig_mapping
from torch.ao.quantization.quantize_fx import convert_fx, prepare_fx
from torch.utils.data import DataLoader

from .baseline import epoch_pass, hashes, write_json
from .compression import prune_registered_channels, registered_channel_groups
from .inference import benchmark, prepare_model_for_fx, preserve_shufflenet_pool_rank
from .kaggle_runner import verify
from .registry import CLASSES, load_splits, model_for, split_digest


def run(source, data, output, revision, batch_size):
    verify(source)
    cfg = json.loads((source / "config.json").read_text())
    arch, dataset = cfg["model"], cfg["dataset"]
    if cfg.get("recipe", "scratch") != "scratch":
        raise ValueError("Expected the scratch evaluation protocol")
    (train, validation, test), indices = load_splits(dataset, data, cfg["image_size"], download=False)
    if split_digest(indices) != cfg["split_sha256"]:
        raise ValueError("Split digest mismatch")
    torch.set_num_threads(3)
    cpu = torch.device("cpu")
    parent = model_for(arch, CLASSES[dataset]).eval()
    parent.load_state_dict(torch.load(source / "weights.pt", map_location=cpu, weights_only=True))
    groups = registered_channel_groups(parent, arch)
    loader = DataLoader(validation, batch_size=batch_size)
    loss = nn.CrossEntropyLoss()
    reference = epoch_pass(parent, loader, cpu, loss)["accuracy"]
    probes = {}
    for group in groups:
        variant, _, _ = prune_registered_channels(parent, arch, {group: 0.2})
        probes[group] = reference - epoch_pass(variant, loader, cpu, loss)["accuracy"]
    ordered = sorted(groups, key=probes.get)
    widths = {group: groups[group][0].out_channels for group in ordered}
    budget = round(sum(widths.values()) * .35)
    remaining = budget
    plan = {}
    for group, width in widths.items():
        count = min(remaining, width // 2)
        plan[group] = count / width
        remaining -= count
    if remaining:
        raise ValueError("Cannot match guided channel budget")
    variant, _, realized = prune_registered_channels(parent, arch, plan)
    preserve = ordered[-max(1, len(ordered)//4):]
    engine = next((e for e in ("x86", "fbgemm", "onednn") if e in torch.backends.quantized.supported_engines), None)
    if engine is None:
        raise ValueError("Static CPU quantization backend unavailable")
    torch.backends.quantized.engine = engine
    mapping = get_default_qconfig_mapping(engine)
    for group in preserve:
        key = f"^{group.replace('.', '[.]')}([.]|$)"
        mapping.set_module_name_regex(key, None)
    calibration_loader = DataLoader(train, batch_size=batch_size)
    first = next(iter(calibration_loader))[0]
    prepared = prepare_fx(prepare_model_for_fx(variant), mapping, (first,))
    calibrated = 0
    with torch.inference_mode():
        for index, (images, _) in enumerate(calibration_loader):
            if calibrated >= 2048:
                break
            prepared(images)
            calibrated += len(images)
    model = convert_fx(prepared)
    if arch == "shufflenet_v2_x1_0":
        preserve_shufflenet_pool_rank(model)
    invoked = {str(node.target) for node in model.graph.nodes if node.op == "call_module"}
    conv = {name: type(module).__module__ for name, module in model.named_modules()
            if name in invoked and "Conv" in type(module).__name__}
    quantized = sum(".quantized." in item for item in conv.values())
    floating = len(conv) - quantized
    if not quantized or not floating:
        raise ValueError(f"Expected mixed convolution coverage, observed {conv}")
    test_result = epoch_pass(model, DataLoader(test, batch_size=batch_size), cpu, loss)
    timing = benchmark(model, validation[0][0].unsqueeze(0), warmups=20, repeats=100)
    output.mkdir(parents=True, exist_ok=False)
    torch.save(model.state_dict(), output / "weights.pt")
    with (source / "checksums.json").open("rb") as stream:
        parent_digest = hashlib.file_digest(stream, "sha256").hexdigest()
    write_json(output / "result.json", dict(status="completed", architecture=arch, dataset=dataset,
        configuration=dict(method="sensitivity_guided", fraction=.35, precision="mixed_int8", finetune_epochs=0),
        source_revision=revision, split_sha256=cfg["split_sha256"], source_checksums_sha256=parent_digest,
        test=test_result, pruning={"achieved_fraction": realized}, serialized_weights_bytes=(output/"weights.pt").stat().st_size,
        calibration=dict(split="training", examples=calibrated), inference=timing, engine=engine,
        evaluation_batch_size=batch_size,
        sensitivity=probes, channel_plan=plan, fp32_groups=preserve, convolution_modules=conv,
        quantized_conv_count=quantized, floating_conv_count=floating))
    write_json(output / "checksums.json", hashes(output))
    print(arch, dataset, f"{test_result['accuracy']:.2%}", quantized, "INT8 convs,", floating, "FP32 convs")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("source", "data", "output"):
        parser.add_argument(field, type=Path)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--batch-size", type=int, choices=(16, 32, 64, 128), default=128)
    args = parser.parse_args()
    run(args.source, args.data, args.output, args.revision, args.batch_size)
