"""Export verified per-variant transfer compression results and publication plots."""
import argparse
import json
from pathlib import Path

from .baseline import hashes, write_json
from .five_table_report import digest
from .optimizer_pilot import write_csv

CONDITIONS = (("none", 0), *(("structured", r) for r in (10, 20, 30, 40, 50)),
              *(("unstructured", r) for r in (10, 20, 30, 40)))


def collect(parent, root, device, precisions):
    parent_hash = digest(parent / "checksums.json")
    rows, samples, evidence = [], [], {}
    for method, ratio in CONDITIONS:
        for precision in precisions:
            name = f"{method}-{ratio}-{precision}"
            folder = root / name
            manifest = json.loads((folder / "checksums.json").read_text())
            if hashes(folder) != manifest:
                raise ValueError(f"Checksum mismatch: {folder}")
            result = json.loads((folder / "result.json").read_text())
            config = result["configuration"]
            assert result["status"] == "completed" and result["test"]["examples"] == 10_000
            assert result["source_checksums_sha256"] == parent_hash
            assert result["source_recipe"] == "imagenet-transfer" and result["input_size"] == 96
            assert (config["method"], config["fraction"], config["precision"], config["device"]) == (
                method, ratio / 100, precision, device)
            assert config["finetune_epochs"] == 0
            latency = result["inference"]
            identifier = f"{device}-{name}"
            rows.append(dict(variant=identifier, device=device, method=method, target_percent=ratio,
                             achieved_fraction=result["pruning"]["achieved_fraction"],
                             precision=precision, test_accuracy=result["test"]["accuracy"],
                             test_examples=result["test"]["examples"],
                             weights_bytes=result["serialized_weights_bytes"],
                             median_ms=latency["median_batch_latency_s"]*1000,
                             p95_ms=latency["p95_batch_latency_s"]*1000,
                             gpu_energy_j=latency["gpu_only_energy_j"],
                             quantized_convolutions=result["precision_conversion"]["quantized_convolution_modules"]))
            samples.extend(dict(variant=identifier, sample=i, latency_ms=1000*seconds)
                           for i,seconds in enumerate(latency["raw_batch_latency_s"],1))
            evidence[identifier] = dict(result=result, original_checksums=manifest)
    return rows, samples, evidence


def collect_guided(parent, folder):
    manifest = json.loads((folder / "checksums.json").read_text())
    if hashes(folder) != manifest:
        raise ValueError(f"Checksum mismatch: {folder}")
    result = json.loads((folder / "result.json").read_text())
    config = result["configuration"]
    if (result["status"] != "completed" or result["test"]["examples"] != 10_000
            or result["source_checksums_sha256"] != digest(parent / "checksums.json")
            or result["source_recipe"] != "imagenet-transfer" or result["input_size"] != 96
            or config["method"] != "sensitivity_guided" or config["precision"] != "mixed_int8"
            or not result["quantized_conv_count"] or not result["floating_conv_count"]):
        raise ValueError("Guided result lineage or precision is inconsistent")
    latency = result["inference"]
    identifier = "cpu-guided-35-mixed"
    row = dict(variant=identifier, device="cpu", method="guided", target_percent=35,
               achieved_fraction=result["pruning"]["achieved_fraction"], precision="mixed_int8",
               test_accuracy=result["test"]["accuracy"], test_examples=result["test"]["examples"],
               weights_bytes=result["serialized_weights_bytes"],
               median_ms=1000*latency["median_batch_latency_s"],
               p95_ms=1000*latency["p95_batch_latency_s"], gpu_energy_j=latency["gpu_only_energy_j"],
               quantized_convolutions=result["quantized_conv_count"])
    samples = [dict(variant=identifier, sample=i, latency_ms=1000*seconds)
               for i, seconds in enumerate(latency["raw_batch_latency_s"], 1)]
    return row, samples, dict(result=result, original_checksums=manifest)


def render(output, rows, parent_checkpoint):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    devices = list(dict.fromkeys(row["device"] for row in rows))
    lines = ["# Compression of the 94.77% MobileNetV2 transfer checkpoint", "",
             "All variants use the same frozen parent, 96-pixel input preprocessing and the full official CIFAR-10 test set.",
             "The fixed grid uses zero-shot pruning and post-training quantization. "
             "The guided variant, when available, uses validation-ranked blocks and training-only calibration.", "",
             f"Parent weights SHA-256: `{parent_checkpoint}`.", "",
             "| Device | Method | Target | Precision | Test accuracy | Weights (MiB) | Batch-1 median (ms) |",
             "|---|---|---:|---|---:|---:|---:|"]
    for row in rows:
        lines.append(f"| {row['device']} | {row['method']} | {row['target_percent']}% | "
                     f"{row['precision']} | {row['test_accuracy']:.2%} | {row['weights_bytes']/2**20:.2f} | "
                     f"{row['median_ms']:.3f} |")
    lines += ["", "The 90% line is a reporting reference. Cross-device latency is reported separately. "
              "Whole-device power and physical edge deployment were not measured.", "",
              "![Test accuracy by pruning fraction](accuracy.png)", "",
              "![Accuracy and stored size](accuracy-size.png)", "",
              "![Latency and test accuracy](latency-accuracy.png)", ""]
    (output/"results.md").write_text("\n".join(lines),encoding="utf-8",newline="\n")
    fig, axes = plt.subplots(1,len(devices),squeeze=False,figsize=(6.5*len(devices),4),layout="constrained")
    for device, axis in zip(devices,axes[0]):
        for precision in dict.fromkeys(r["precision"] for r in rows if r["device"]==device):
            for method in ("structured","unstructured"):
                selected = [r for r in rows if r["device"]==device and r["precision"]==precision and
                            r["method"] in ("none",method)]
                if not selected:
                    continue
                axis.plot([r["target_percent"] for r in selected],[100*r["test_accuracy"] for r in selected],
                          marker="o",label=f"{method} / {precision.upper()}")
        guided = [r for r in rows if r["device"]==device and r["method"]=="guided"]
        if guided:
            axis.scatter([r["target_percent"] for r in guided],
                         [100*r["test_accuracy"] for r in guided], marker="D",label="guided / mixed INT8")
        axis.axhline(90,color="#888888",linestyle="--",label="90% reference")
        axis.set(xlabel="Target pruning (%)",ylabel="Official test accuracy (%)",title=device.upper())
        axis.legend(frameon=False,fontsize=8)
    fig.savefig(output/"accuracy.png",dpi=240)
    plt.close(fig)
    fig, axis = plt.subplots(figsize=(7,4),layout="constrained")
    predicates = list(dict.fromkeys((r["device"],r["precision"]) for r in rows))
    for device, precision in predicates:
        selected = [r for r in rows if (r["device"],r["precision"])==(device,precision)]
        axis.scatter([r["weights_bytes"]/2**20 for r in selected],[r["test_accuracy"]*100 for r in selected],
                     label=f"{device.upper()} / {precision.upper()}")
    axis.set(xlabel="Serialized weights (MiB)",ylabel="Official test accuracy (%)")
    axis.legend(frameon=False)
    fig.savefig(output/"accuracy-size.png",dpi=240)
    plt.close(fig)
    fig, axes = plt.subplots(1,len(devices),squeeze=False,figsize=(6.5*len(devices),4),layout="constrained")
    for device, axis in zip(devices, axes[0]):
        for precision in dict.fromkeys(r["precision"] for r in rows if r["device"]==device):
            selected = [r for r in rows if r["device"]==device and r["precision"]==precision]
            axis.scatter([r["median_ms"] for r in selected],[r["test_accuracy"]*100 for r in selected],
                         label=precision.upper())
        axis.set(xlabel="Median batch-1 latency (ms)",ylabel="Official test accuracy (%)",title=device.upper())
        axis.legend(frameon=False)
    fig.savefig(output/"latency-accuracy.png",dpi=240)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parent",type=Path)
    parser.add_argument("cpu",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--cuda",type=Path)
    parser.add_argument("--guided",type=Path)
    args = parser.parse_args()
    rows, timing, evidence = collect(args.parent,args.cpu,"cpu",("fp32","int8"))
    if args.cuda:
        more, samples, additions = collect(args.parent,args.cuda,"cuda",("fp32","fp16"))
        rows.extend(more)
        timing.extend(samples)
        evidence.update(additions)
    if args.guided:
        row, samples, data = collect_guided(args.parent, args.guided)
        rows.append(row)
        timing.extend(samples)
        evidence[row["variant"]] = data
    args.output.mkdir(parents=True,exist_ok=False)
    write_csv(args.output/"variants.csv", rows)
    write_csv(args.output/"raw-latency.csv", timing)
    write_json(args.output/"variant-evidence.json", evidence)
    render(args.output, rows, digest(args.parent/"weights.pt"))
    write_json(args.output/"checksums.json", hashes(args.output))


if __name__=="__main__":
    main()
