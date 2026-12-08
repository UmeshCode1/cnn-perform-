"""Measure MobileNetV2 expansion-block sensitivity and matched pruning controls."""
import argparse
from copy import deepcopy
import json
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader

from .baseline import apply_transfer_preprocessing, epoch_pass, hashes, write_json
from .compression import apply_channel_plan
from .kaggle_runner import verify
from .optimizer_pilot import write_csv
from .registry import CLASSES, load_splits, model_for, split_digest


def run(source, data, output, revision, threads):
    verify(source)
    config = json.loads((source / "config.json").read_text())
    if config["model"] != "mobilenet_v2":
        raise ValueError("Expected a verified MobileNetV2 checkpoint")
    dataset = config["dataset"]
    splits, indices = load_splits(dataset, data, config["image_size"], download=False)
    if split_digest(indices) != config["split_sha256"]:
        raise ValueError("Checkpoint and validation split disagree")
    if config.get("recipe") == "imagenet-transfer":
        apply_transfer_preprocessing(splits, config["image_size"])
    _, validation, _ = splits
    torch.set_num_threads(threads)
    device = torch.device("cpu")
    model = model_for("mobilenet_v2", CLASSES[dataset]).eval()
    model.load_state_dict(torch.load(source / "weights.pt", map_location=device, weights_only=True))
    loader = DataLoader(validation, batch_size=128)
    loss = nn.CrossEntropyLoss()

    def evaluate(net):
        return epoch_pass(net, loader, device, loss)["accuracy"]

    ref = evaluate(model)
    fixed, fixed_plan = apply_channel_plan(model, 0.2)
    rows = []
    for name, detail in fixed_plan["blocks"].items():
        variant, plan = apply_channel_plan(model, {name: 0.2})
        accuracy = evaluate(variant)
        rows.append(dict(layer=name, sensitivity_pp=100 * (ref - accuracy), target_ratio=0.2,
                         realized_ratio=plan["blocks"][name]["achieved_fraction"],
                         precision="FP32", validation_accuracy=accuracy,
                         validation_accuracy_impact_pp=100 * (accuracy-ref),
                         original_channels=detail["original_channels"]))
        print(name, f"{100 * (accuracy-ref):+.2f} pp", flush=True)
    target = sum(r["original_channels"]-r["retained_channels"] for r in fixed_plan["blocks"].values())
    remaining = target
    assignment = {}
    for row in sorted(rows, key=lambda item: item["sensitivity_pp"]):
        channels = row["original_channels"]
        removed = min(remaining, round(0.4 * channels))
        assignment[row["layer"]] = removed / channels
        remaining -= removed
    if remaining:
        raise ValueError("Could not match channel-removal budget")
    adaptive, adaptive_plan = apply_channel_plan(model, assignment)
    actual = sum(r["original_channels"]-r["retained_channels"] for r in adaptive_plan["blocks"].values())
    if actual != target:
        raise ValueError("Realized pruning budgets differ")
    variants = []
    for name, candidate, removed in (("Dense FP32", model, 0), ("Fixed 20% FP32", fixed, target),
                                      ("Sensitivity-guided FP32", adaptive, actual)):
        variants.append(dict(configuration=name, validation_accuracy=ref if not removed else evaluate(candidate),
                             expansion_channels_removed=removed,
                             parameters=sum(parameter.numel() for parameter in candidate.parameters())))
    for row in rows:
        row["guided_ratio"] = assignment[row["layer"]]
    output.mkdir(parents=True, exist_ok=False)
    write_csv(output / "layers.csv", rows)
    write_csv(output / "matched-pruning.csv", variants)
    write_json(output / "protocol.json", dict(revision=revision, parent=hashes(source),
               split_sha256=config["split_sha256"], validation_examples=len(validation), torch=str(torch.__version__),
               threads=threads, precision="fp32", device="cpu", layer_probe=0.2,
               held_out_test="reserved", fine_tuning=False,
               sensitivity="reference accuracy minus accuracy after pruning one expansion block",
               allocation="fill least-sensitive blocks first up to 40%, matching total removed expansion channels"))
    write_json(output / "checksums.json", hashes(output))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "data", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    run(args.source, args.data, args.output, args.revision, args.threads)
