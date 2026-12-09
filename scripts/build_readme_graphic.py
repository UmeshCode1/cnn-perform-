"""Build the README's animated and static benchmark summary graphics."""
import csv
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "docs" / "assets"
DATA = ROOT / "results" / "verified-five-tables" / "all-datasets-five-tables.csv"
with DATA.open(encoding="utf-8", newline="") as stream:
    records = list(csv.DictReader(stream))
measured = [row for row in records if row["status"] == "Measured"]
datasets = {row["dataset"] for row in measured}
models = {row["architecture"] for row in measured}
stages = ("Train baseline", "Compress", "Evaluate", "Verify", "Publish")


def font(size, bold=False):
    names = ("DejaVuSans-Bold.ttf", "segoeuib.ttf") if bold else ("DejaVuSans.ttf", "segoeui.ttf")
    for name in names:
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default(size=size)


def frame(active):
    canvas = Image.new("RGB", (1100, 424), "#0b1728")
    draw = ImageDraw.Draw(canvas)
    draw.rounded_rectangle((25, 24, 1075, 400), 25, fill="#102137", outline="#314a67", width=2)
    draw.text((58, 49), "CNN OPTIMIZATION BENCHMARK", font=font(21, True), fill="#80dfd3")
    draw.text((58, 92), "Training, compression, and verification", font=font(34, True), fill="#f1f7ff")
    draw.text((59, 147), "Research project by Umesh Patel", font=font(21), fill="#b9cee4")
    for i, (value, label) in enumerate(((len(measured), "Verified results"), (len(datasets), "Datasets"), (len(models), "CNN architectures"))):
        x = 58 + i*338
        draw.rounded_rectangle((x, 198, x+305, 291), 12, fill="#172f49", outline="#31516e")
        draw.text((x+17, 209), str(value), font=font(34, True), fill="#f1f7ff")
        draw.text((x+17, 255), label, font=font(17), fill="#b9cee4")
    for i, stage in enumerate(stages):
        x = 58 + i*202
        highlight = active is None or i == active
        fill = "#136e69" if highlight else "#233c57"
        draw.rounded_rectangle((x, 324, x+185, 370), 9, fill=fill)
        draw.text((x+92,347),stage,font=font(18, True),fill="#ffffff",anchor="mm")
        if i < len(stages)-1:
            draw.line((x+188,347,x+200,347),fill="#80a8c4",width=2)
    return canvas


OUTPUT.mkdir(parents=True, exist_ok=True)
still = frame(None)
still.save(OUTPUT / "benchmark-overview.png", optimize=True)
frames = [frame(i) for i in range(len(stages))]
still.save(OUTPUT / "benchmark-overview.gif", save_all=True, append_images=[*frames,still],
           duration=[1600,*([650]*len(stages)),2500], loop=1, optimize=True)


def transfer_comparison():
    csv_path = ROOT / "results" / "mobilenetv2-transfer-compression-kaggle-t4" / "variants.csv"
    with csv_path.open(encoding="utf-8", newline="") as stream:
        variants = {row["variant"]: row for row in csv.DictReader(stream)}
    selections = (
        ("cuda-none-0-fp32", "Dense FP32"),
        ("cuda-none-0-fp16", "Dense FP16"),
        ("cuda-unstructured-40-fp16", "40% unstructured FP16"),
    )
    canvas = Image.new("RGB", (1100, 376), "#0b1728")
    draw = ImageDraw.Draw(canvas)
    draw.rounded_rectangle((25, 24, 1075, 352), 25, fill="#102137", outline="#314a67", width=2)
    draw.text((58, 47), "MobileNetV2 transfer on Kaggle T4", font=font(31, True), fill="#f1f7ff")
    test_count = int(variants[selections[0][0]]["test_examples"])
    draw.text((59, 91), f"CIFAR-10 official test split | {test_count:,} images | Batch-1 latency",
              font=font(19), fill="#b9cee4")
    for i, (identifier, label) in enumerate(selections):
        row = variants[identifier]
        assert int(row["test_examples"]) == test_count
        x = 58 + i*338
        draw.rounded_rectangle((x, 136, x+305, 320), 12, fill="#172f49", outline="#31516e")
        draw.text((x+16, 152), label, font=font(19, True), fill="#f1f7ff")
        draw.text((x+16, 188), f'{float(row["test_accuracy"]):.2%}', font=font(40, True), fill="#80dfd3")
        draw.text((x+17, 243), "Held-out accuracy", font=font(16), fill="#b9cee4")
        latency = float(row["median_ms"])
        size = int(row["weights_bytes"]) / 2**20
        draw.text((x+17, 277), f"{latency:.2f} ms median  |  {size:.2f} MiB", font=font(17), fill="#f1f7ff")
    canvas.save(OUTPUT / "t4-transfer-comparison.png", optimize=True)


transfer_comparison()
