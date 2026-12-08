"""Build the eight-dataset, five-table report from checksum-verified results."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.pagesizes import landscape, letter
from reportlab.pdfgen import canvas
from reportlab.platypus import Table, TableStyle

DATASETS = ("CIFAR-10", "MNIST", "Fashion-MNIST", "SVHN", "CIFAR-100", "STL-10", "EuroSAT", "BloodMNIST")
MODELS = ("MobileNetV2", "ResNet-18", "ShuffleNetV2", "VGG-16", "SimpleCNN", "EfficientNet-B0")
TABLES = (
    ("Dense baseline", 0, "FP32"),
    ("Structured channel pruning", 30, "FP32"),
    ("Structured pruning + quantization", 30, "Static INT8"),
    ("High compression + quantization", 50, "Static INT8"),
    ("Sensitivity-guided mixed precision", 35, "Mixed INT8"),
)
PILOTS = ("structured30-fp32", "structured30-int8", "structured50-int8")
SCRATCH_DATASETS = dict(zip(
    ("cifar10", "mnist", "fashion_mnist", "svhn", "cifar100", "stl10", "eurosat", "bloodmnist"),
    DATASETS,
))
HELD_OUT_COUNTS = dict(cifar10=10000, mnist=10000, fashion_mnist=10000, svhn=26032,
                       cifar100=10000, stl10=8000, bloodmnist=3421)
NAVY = colors.HexColor("#183654")
GRAY = colors.HexColor("#526579")


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def bundle_files_present(folder):
    """Detect interrupted or in-progress downloads before checking their digests."""
    manifest = folder / "checksums.json"
    if not manifest.is_file() or any(folder.glob("*.kaggle-partial")):
        return False
    expected = json.loads(manifest.read_text(encoding="utf-8"))
    return all((folder / name).is_file() for name in expected)


def verified(folder, test_examples=10_000, required_files=("result.json",)):
    expected = json.loads((folder / "checksums.json").read_text(encoding="utf-8"))
    if (not set(required_files).issubset(expected)
            or any(Path(name).name != name or digest(folder / name) != value
                   for name, value in expected.items())):
        raise ValueError(f"Checksum mismatch in {folder}")
    result = json.loads((folder / "result.json").read_text(encoding="utf-8"))
    test = result["test"]
    if (result["status"] != "completed" or test["examples"] <= 0
            or (test_examples is not None and test["examples"] != test_examples)
            or not math.isfinite(test["accuracy"]) or not 0 <= test["accuracy"] <= 1):
        raise ValueError(f"Incomplete or invalid held-out test result in {folder}")
    return result


def collect(base, runs, output, resnet=None, compression_roots=(), extra_baselines=()):
    baseline = verified(base)
    source = json.loads((base / "config.json").read_text())
    if (source["model"], source["dataset"]) != ("mobilenet_v2", "cifar10"):
        raise ValueError("Unexpected baseline identity")
    observations = {1: baseline}
    parent_hash = digest(base / "checksums.json")
    for index, name in enumerate(PILOTS, 2):
        folder = runs / f"pdf-table-{name}"
        result = verified(folder)
        config = result["configuration"]
        if (result["source_checksums_sha256"] != parent_hash or config["method"] != "structured"
                or config["fraction"] != TABLES[index-1][1]/100 or config["finetune_epochs"] != 0
                or config["precision"] != ("fp32" if index == 2 else "int8")):
            raise ValueError(f"Unexpected protocol for {name}")
        observations[index] = result
        (output / f"{name}.json").write_bytes((folder / "result.json").read_bytes())
        (output / f"{name}-source-checksums.json").write_bytes((folder / "checksums.json").read_bytes())
    guided = runs / "pdf-table-guided35-mixed"
    if guided.exists():
        result = verified(guided)
        config = result["configuration"]
        if (result["source_checksums_sha256"] != parent_hash or config != dict(
                method="sensitivity_guided", fraction=0.35, precision="mixed_int8", finetune_epochs=0)
                or not result["quantized_conv_count"] or not result["floating_conv_count"]):
            raise ValueError("Unexpected guided mixed precision protocol")
        observations[5] = result
        for name in ("result.json", "checksums.json"):
            (output / f"guided35-mixed-{name}").write_bytes((guided / name).read_bytes())
    mnist = runs / "mnist-simplecnn-20ep"
    mnist_result = None
    if (mnist / "checksums.json").exists():
        mnist_result = verified(mnist)
        mnist_config = json.loads((mnist / "config.json").read_text())
        if (mnist_config["dataset"], mnist_config["model"], mnist_config["epochs"]) != ("mnist", "simple_cnn", 20):
            raise ValueError("Unexpected MNIST baseline protocol")
        for name in ("config.json", "result.json", "checksums.json", "metrics.csv"):
            (output / f"mnist-simplecnn-{name}").write_bytes((mnist / name).read_bytes())
    resnet_result = None
    if resnet is not None:
        resnet_result = verified(resnet)
        config = json.loads((resnet / "config.json").read_text())
        if (config["dataset"], config["model"], config["epochs"], config["image_size"],
                config["split_sha256"], config.get("recipe", "scratch")) != (
                "cifar10", "resnet18", 20, 32, source["split_sha256"], "scratch"):
            raise ValueError("Unexpected ResNet-18 baseline protocol")
        for name in ("config.json", "result.json", "checksums.json", "metrics.csv"):
            (output / f"cifar10-resnet18-{name}").write_bytes((resnet / name).read_bytes())
    matrix = {}
    split_by_dataset = {"cifar10": source["split_sha256"]}
    if mnist_result:
        split_by_dataset["mnist"] = mnist_config["split_sha256"]
    model_names = dict(zip(("mobilenet_v2", "resnet18", "shufflenet_v2_x1_0",
                            "vgg16", "simple_cnn", "efficientnet_b0"), MODELS))
    parents = [
        ("MNIST", "SimpleCNN", "mnist-simplecnn", mnist),
        ("CIFAR-10", "ResNet-18", "cifar10-resnet18", resnet),
    ]
    for folder in extra_baselines:
        config = json.loads((folder / "config.json").read_text())
        dataset_key = config["dataset"]
        dataset = SCRATCH_DATASETS[dataset_key]
        result = verified(folder, HELD_OUT_COUNTS.get(dataset_key),
                          ("config.json", "result.json", "metrics.csv", "splits.json",
                           "weights.pt", "checkpoint.pt"))
        indices = json.loads((folder / "splits.json").read_text())
        split = hashlib.sha256(json.dumps(indices, sort_keys=True).encode()).hexdigest()
        if dataset_key == "eurosat":
            # EuroSAT partitions share a single dataset index space.
            combined = [i for name in ("train", "validation", "test") for i in indices[name]]
            if sorted(combined) != list(range(len(combined))):
                raise ValueError(f"EuroSAT partitions overlap or omit examples in {folder}")
        key = dataset, model_names[config["model"]], 1
        if ((config["epochs"], config["seed"], config["image_size"], config["batch_size"],
             config["lr"], config.get("recipe", "scratch"), config["split_sha256"])
                != (20, 3407, 32, 128, 0.001, "scratch", split)
                or split_by_dataset.setdefault(dataset_key, split) != split
                or len(indices["test"]) != result["test"]["examples"]
                or [entry["epoch"] for entry in result["history"]] != list(range(1, 21))
                or key in matrix or key in {
                    ("CIFAR-10", "MobileNetV2", 1), ("CIFAR-10", "ResNet-18", 1),
                    ("MNIST", "SimpleCNN", 1)}):
            raise ValueError(f"Unexpected or duplicate scratch baseline in {folder}")
        prefix = f'{config["dataset"]}-{config["model"]}'
        for name in ("config.json", "result.json", "checksums.json", "metrics.csv", "splits.json"):
            (output / f"{prefix}-{name}").write_bytes((folder / name).read_bytes())
        matrix[key] = result, f"{prefix}-result.json"
        parents.append((dataset, key[1], prefix, folder))
    for dataset, architecture, key, folder in parents:
        if folder is None or not (folder / "checksums.json").exists():
            continue
        parent_digest = digest(folder / "checksums.json")
        parent_config = json.loads((folder / "config.json").read_text())
        for index, ratio, precision in ((2, 30, "fp32"), (3, 30, "int8"), (4, 50, "int8"),
                                        (5, 35, "mixed_int8")):
            slug = f"{key}-{ratio}-{precision}"
            candidates = [root / slug for root in compression_roots if bundle_files_present(root / slug)]
            if not candidates:
                continue
            if len(candidates) != 1:
                raise ValueError(f"Duplicate compression output for {slug}")
            variant = candidates[0]
            parent_test = json.loads((folder / "result.json").read_text())["test"]
            observed = verified(variant, parent_test["examples"], ("result.json", "weights.pt"))
            config = observed["configuration"]
            if (observed["source_checksums_sha256"] != parent_digest
                    or observed["architecture"] != parent_config["model"]
                    or observed["dataset"] != parent_config["dataset"]
                    or observed["split_sha256"] != parent_config["split_sha256"]
                    or (config["method"], config["fraction"], config["precision"], config["finetune_epochs"])
                    != ("sensitivity_guided" if index == 5 else "structured", ratio / 100, precision, 0)
                    or (index == 5 and (not observed["quantized_conv_count"]
                                        or not observed["floating_conv_count"]))):
                raise ValueError(f"Unexpected protocol for {slug}")
            evidence = f"{slug}-result.json"
            matrix[(dataset, architecture, index)] = observed, evidence
            for name in ("result.json", "checksums.json"):
                (output / f"{slug}-{name}").write_bytes((variant / name).read_bytes())
    rows = []
    for dataset in DATASETS:
        for number, (condition, requested, precision) in enumerate(TABLES, 1):
            for architecture in MODELS:
                run = observations.get(number) if (dataset, architecture) == ("CIFAR-10", "MobileNetV2") else None
                evidence = None
                if run:
                    evidence = {1: "mobilenetv2-cifar10-kaggle-pilot",
                                5: "guided35-mixed-result.json"}.get(number)
                    if evidence is None:
                        evidence = f"{PILOTS[number-2]}.json"
                if (dataset, architecture, number) == ("MNIST", "SimpleCNN", 1) and mnist_result:
                    run, evidence = mnist_result, "mnist-simplecnn-result.json"
                if (dataset, architecture, number) == ("CIFAR-10", "ResNet-18", 1) and resnet_result:
                    run, evidence = resnet_result, "cifar10-resnet18-result.json"
                if (dataset, architecture, number) in matrix:
                    run, evidence = matrix[(dataset, architecture, number)]
                rows.append(dict(dataset=dataset, table=number, architecture=architecture, condition=condition,
                                 target_pruning_percent=requested, precision=precision,
                                 training_track="scratch parent" if run else None,
                                 realized_channel_pruning=(run["pruning"]["achieved_fraction"] if number > 1 else 0) if run else None,
                                 official_test_accuracy=run["test"]["accuracy"] if run else None,
                                 test_examples=run["test"]["examples"] if run else None,
                                 serialized_weights_bytes=run["serialized_weights_bytes"] if run else None,
                                 whole_device_power_w=None, status="Measured" if run else "Pending",
                                 evidence=evidence))
    return rows


def text(pdf, x, y, message, size=9, bold=False, color=NAVY):
    pdf.setFillColor(color)
    pdf.setFont("Helvetica-Bold" if bold else "Helvetica", size)
    pdf.drawString(x, y, message)


def draw_table(pdf, x, top, grid, widths, *, row_height=16):
    t = Table(grid, colWidths=widths, rowHeights=[21]+[row_height]*(len(grid)-1))
    t.setStyle(TableStyle([
        ("BACKGROUND",(0,0),(-1,0),NAVY),("TEXTCOLOR",(0,0),(-1,0),colors.white),
        ("FONTNAME",(0,0),(-1,0),"Helvetica-Bold"),("FONTSIZE",(0,0),(-1,-1),7.6),
        ("VALIGN",(0,0),(-1,-1),"MIDDLE"),("LEFTPADDING",(0,0),(-1,-1),6),
        ("ROWBACKGROUNDS",(0,1),(-1,-1),[colors.white,colors.HexColor("#eef3f7")]),
        ("LINEBELOW",(0,1),(-1,-1),0.25,colors.HexColor("#d0dbe5")),
    ]))
    _, height = t.wrapOn(pdf, sum(widths), 500)
    t.drawOn(pdf, x, top-height)


def accuracy(row):
    return f"{row['official_test_accuracy']:.2%}" if row["status"] == "Measured" else "Pending"


def collected_baselines(root):
    """Find completed scratch outputs from the dataset batches and single-run retries."""
    excluded = {("cifar10", "mobilenet_v2"), ("cifar10", "resnet18"), ("mnist", "simple_cnn")}
    candidates = sorted(root.glob("cnn-master-*/baselines/*/checksums.json"))
    candidates.extend(sorted(root.glob("cnn-*/baseline/checksums.json")))
    candidates.extend(sorted(root.glob("cnn-*/cnn-scratch/artifacts/baselines/*/baseline/checksums.json")))
    for manifest in candidates:
        folder = manifest.parent
        if not bundle_files_present(folder):
            continue
        config = json.loads((folder / "config.json").read_text(encoding="utf-8"))
        if (config["dataset"], config["model"]) not in excluded:
            yield folder


def render(rows, output):
    pdf = canvas.Canvas(str(output), pagesize=landscape(letter))
    pdf.setTitle("CNN Optimization Benchmark | Verified five-table report")
    pdf.setAuthor("CNN Optimization Benchmark")
    text(pdf,36,557,"CNN Optimization Benchmark",26,True)
    text(pdf,36,535,"Verified five-table report | Eight datasets, six architectures",13)
    available = [r for r in rows if r["status"] == "Measured"]
    text(pdf,36,501,f"{len(available)} measured rows across {len(rows)} protocol cells",12,True)
    overview = available[:20]
    draw_table(pdf,36,480,[["Dataset","Architecture","Table","Held-out test","Weights (MiB)","Power"]] +
               [[r["dataset"],r["architecture"],f"T{r['table']}",accuracy(r),
                 f"{r['serialized_weights_bytes']/2**20:.2f}","Unavailable"] for r in overview],
               [106,118,67,100,100,110],row_height=13)
    notes = [
        "Evidence comes from the repository's independently recorded, checksum-verified runs.",
        "The source PDF supplies table names and layout. Historical figures require original run evidence.",
        "The measured baseline is the 20-epoch scratch track. Compression variants use that checkpoint without fine-tuning.",
        "Dataset pages list all results. This overview shows up to 20 measurements.",
        "Pending means no verified run matches that dataset, architecture and protocol.",
        "Power requires whole-device telemetry. Weight size is serialized artifact size in MiB.",
        "Earlier 20% pruning with distillation is outside the 30%/50% protocols in these tables.",
    ]
    for i,line in enumerate(notes):
        text(pdf,36,min(280, 480-21-len(overview)*13-18)-i*18,line,9,color=GRAY)
    for page,dataset in enumerate(DATASETS,2):
        text(pdf,36,28,f"CNN Optimization Benchmark  |  {page-1:02d} / 09",8,color=GRAY)
        pdf.showPage()
        text(pdf,36,555,dataset,23,True)
        text(pdf,36,534,"Held-out test results by architecture and intervention",10,color=GRAY)
        for number,(title,_,_) in enumerate(TABLES,1):
            x = 36 if number <= 2 else 406
            top = {1:505,2:355,3:505,4:355,5:205}[number]
            text(pdf,x,top,f"Table {number}  |  {title}",10,True)
            entries = [r for r in rows if r["dataset"] == dataset and r["table"] == number]
            grid = [["Architecture","Test accuracy","Prune*","Precision","MiB","Power"]]
            for r in entries:
                actual = r["realized_channel_pruning"]
                target = r["target_pruning_percent"]
                grid.append([r["architecture"],accuracy(r),
                    f"{actual:.1%}" if actual is not None else (f"{target}% tgt" if target is not None else "Pending"),
                    r["precision"],f"{r['serialized_weights_bytes']/2**20:.2f}" if r["serialized_weights_bytes"] else "-",
                    "Unavail." if r["status"] == "Measured" else "Pending"])
            draw_table(pdf,x,top-8,grid,[79,63,50,62,35,65])
        text(pdf,36,55,"* Measured rows show pruning as a share of eligible channels. Tgt marks the planned ratio.",8,color=GRAY)
    text(pdf,36,28,"CNN Optimization Benchmark  |  09 / 09",8,color=GRAY)
    pdf.save()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline",type=Path)
    parser.add_argument("runs",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--resnet",type=Path)
    parser.add_argument("--compression-root", action="append", type=Path, default=[])
    parser.add_argument("--additional-baseline", action="append", type=Path, default=[])
    parser.add_argument("--collected-root", type=Path, help="Dispatcher output directory")
    parser.add_argument("--campaign-root", action="append", type=Path, default=[],
                        help="Local scratch campaign output directory")
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    extra = args.additional_baseline
    if args.collected_root:
        extra = [*extra, *collected_baselines(args.collected_root)]
        args.compression_root.extend(sorted(args.collected_root.glob("cnn-*/cnn-scratch/artifacts/compression")))
    for root in args.campaign_root:
        extra.extend(manifest.parent for manifest in sorted(root.glob("baselines/*/baseline/checksums.json")))
        args.compression_root.append(root / "compression")
    rows=collect(args.baseline,args.runs,args.output,args.resnet,args.compression_root,extra)
    with (args.output/"all-datasets-five-tables.csv").open("w",encoding="utf-8",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    render(rows,args.output/"verified-five-tables.pdf")
    checksums={p.name:digest(p) for p in sorted(args.output.iterdir())}
    (args.output/"checksums.json").write_text(json.dumps(checksums,indent=2),encoding="utf-8",newline="\n")


if __name__=="__main__":
    main()
