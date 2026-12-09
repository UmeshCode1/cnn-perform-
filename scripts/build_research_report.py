import csv, statistics as st
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Image, Table, TableStyle, PageBreak

root = Path("results")
source = root / "verified-five-tables"
out = root / "research-report"
tmp = Path("tmp/pdfs/cnn")
out.mkdir(parents=True, exist_ok=True)
tmp.mkdir(parents=True, exist_ok=True)
rows = list(csv.DictReader((source / "all-datasets-five-tables.csv").open()))
datasets = list(dict.fromkeys(r["dataset"] for r in rows))
models = list(dict.fromkeys(r["architecture"] for r in rows))
index = {(r["dataset"], r["architecture"], int(r["table"])): r for r in rows}
assert len(rows) == len(index) == 240 and all(r["status"] == "Measured" for r in rows)
pairs = [(d,m) for d in datasets for m in models]
assert len(pairs) == 48 and set(index) == {(d,m,t) for d,m in pairs for t in range(1,6)}
acc = lambda d,m,t: float(index[d,m,t]["official_test_accuracy"]) * 100
size = lambda d,m,t: int(index[d,m,t]["serialized_weights_bytes"]) / 2**20
palette = ["#254b75","#627c99","#2b8a87","#bd7838","#6553a3"]
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
fig, ax = plt.subplots(figsize=(9,1.55))
ax.set(xlim=(0,1), ylim=(0,1)); ax.axis("off")
steps = ["Dataset and\nfixed split","Train FP32\n20 epochs","Prune and\nquantize","Evaluate on\nheld-out test","Verify hashes\nand publish"]
for i, label in enumerate(steps):
    x = .015 + i*.2
    ax.add_patch(FancyBboxPatch((x,.29),.17,.42,boxstyle="round,pad=0.014",facecolor=palette[i],linewidth=0))
    ax.text(x+.085,.5,label,va="center",ha="center",color="white",weight="bold")
    if i<4: ax.annotate("",(x+.199,.5),(x+.185,.5),arrowprops={"arrowstyle":"->","color":"#252f40"})
fig.savefig(tmp/"workflow.png",dpi=210,bbox_inches="tight"); plt.close(fig)
fig, ax = plt.subplots(figsize=(8,4.4),layout="constrained")
values = [[acc(d,m,1) for m in models] for d in datasets]
im = ax.imshow(values,cmap="YlGnBu",vmin=0,vmax=100,aspect="auto")
ax.set_xticks(range(6),models,rotation=25,ha="right")
ax.set_yticks(range(8),datasets)
for i, row in enumerate(values):
    for j, value in enumerate(row): ax.text(j,i,f"{value:.1f}",ha="center",va="center",color="white" if value>=72 else "#192635")
fig.colorbar(im,ax=ax,label="Held-out accuracy (%)")
fig.savefig(tmp/"baseline.png",dpi=210); plt.close(fig)
fig, axes = plt.subplots(1,2,figsize=(8.5,3.0),layout="constrained")
deltas = [[acc(d,m,t)-acc(d,m,1) for d,m in pairs] for t in range(2,6)]
ratios = [[size(d,m,1)/size(d,m,t) for d,m in pairs] for t in range(2,6)]
for ax, data, ylabel in zip(axes,(deltas,ratios),("Accuracy change (percentage points)","Dense / compressed weight bytes")):
    box = ax.boxplot(data,patch_artist=True)
    for patch,color in zip(box["boxes"],palette[1:]): patch.set_facecolor(color); patch.set_alpha(.50)
    ax.set_xticks(range(1,5),["T2","T3","T4","T5"]); ax.set_ylabel(ylabel); ax.grid(axis="y",alpha=.2)
axes[0].axhline(0,color="#24354a",ls="--",lw=.8)
fig.savefig(tmp/"paired.png",dpi=210); plt.close(fig)

styles = getSampleStyleSheet()
styles["Normal"].fontSize=10
styles["Normal"].leading=15
styles["Heading1"].textColor=colors.HexColor("#152b46")
styles["Heading2"].textColor=colors.HexColor("#254b75")
story=[]
def p(s,style="Normal"):
    story.extend([Paragraph(s,styles[style]),Spacer(1,8)])
def table(data,widths,fs=9):
    t=Table(data,colWidths=widths,repeatRows=1)
    t.setStyle(TableStyle([("BACKGROUND",(0,0),(-1,0),colors.HexColor("#254b75")),("TEXTCOLOR",(0,0),(-1,0),colors.white),("FONTNAME",(0,0),(-1,0),"Helvetica-Bold"),("FONTSIZE",(0,0),(-1,-1),fs),("ROWBACKGROUNDS",(0,1),(-1,-1),[colors.HexColor("#eef3f8"),colors.white]),("TOPPADDING",(0,0),(-1,-1),7),("BOTTOMPADDING",(0,0),(-1,-1),7)]))
    story.extend([t,Spacer(1,13)])
def img(path,w=490,max_height=300):
    item=Image(str(path))
    scale=min(w/item.imageWidth,max_height/item.imageHeight)
    item.drawWidth=item.imageWidth*scale
    item.drawHeight=item.imageHeight*scale
    story.extend([item,Spacer(1,7)])
def page(title):
    if story: story.append(PageBreak())
    p(title,"Heading1")
def link(path,label):
    return f'<link href="https://github.com/UmeshCode1/cnn-perform-/blob/1101428a23ab662e28a6765853e128b00884cbc7/{path}" color="#254b75">{label}</link>'
figures=root/"verified-five-table-figures"
transfer=root/"mobilenetv2-transfer-compression-kaggle-t4"
screen=root/"mobilenetv2-ten-optimizer-screening"

page("CNN Optimization Benchmark")
p("Research report | Verified five-table experiment, 9 December 2026","Heading2")
p("<b>240 measured cells</b> across eight datasets, six CNN architectures, and five protocols. The master CSV contains 48 dense baselines and 192 derived compression evaluations. Every row has a source evidence identifier.")
p("<b>92% accuracy target achieved on CIFAR-10 transfer learning.</b> The verified MobileNetV2 transfer checkpoint achieved 94.77% on the official test split. On Kaggle T4, dense FP16 retained 94.74%, and 40% unstructured pruning with FP16 retained 92.27%. These results use the same 96-pixel transfer checkpoint and belong to a separate study.")
img(tmp/"workflow.png",490,105)
p("Figure 1. Workflow for the scratch baseline and compression study.")
p("Training used 20 epochs, 32-pixel inputs, seed 3407, batch size 128 and a learning rate of 0.001 under the recorded scratch protocol. Compression used frozen parents and zero fine-tuning epochs. The guided pipeline selects layer settings using validation data and uses training-only quantization calibration. The final evaluations use recorded held-out splits.")
table([["ID","Protocol","Target"],["T1","Dense FP32 baseline","0%"],["T2","Structured pruning, FP32","30%"],["T3","Structured pruning, static INT8","30%"],["T4","Structured pruning, static INT8","50%"],["T5","Sensitivity-guided pruning, mixed INT8","35%"]],[47,330,90])
p("Target pruning denotes a requested configuration. The realized fraction and implementation depend on the model and eligible layers. The CSV records realized channel pruning separately.")

page("Baseline accuracy and learning curves")
img(tmp/"baseline.png",490,268)
p("Figure 2. Held-out accuracy for the 48 dense FP32 baselines. Each cell represents one model and dataset, with percentages rounded to one decimal for display.")
fig, axes = plt.subplots(1,3,figsize=(8.5,2.5),layout="constrained",sharey=True)
for ax, dataset, title in zip(axes,("cifar10","cifar100","mnist"),("CIFAR-10","CIFAR-100","MNIST")):
    with (source/f"{dataset}-vgg16-metrics.csv").open() as file:
        metrics = list(csv.DictReader(file))
    for phase,color in (("train",palette[0]),("validation",palette[3])):
        curve = [r for r in metrics if r["phase"] == phase]
        assert len(curve) == 20
        ax.plot([int(r["epoch"]) for r in curve],[100*float(r["accuracy"]) for r in curve],color=color,label=phase.capitalize())
    ax.set(title=title,xlabel="Epoch",ylim=(0,102))
    ax.grid(alpha=.18)
axes[0].set_ylabel("Accuracy (%)")
axes[-1].legend(loc="lower right",fontsize=8)
fig.savefig(tmp/"learning.png",dpi=210); plt.close(fig)
img(tmp/"learning.png",485,180)
p("Figure 3. Recorded VGG-16 training and validation trajectories for the last three completed baselines. A shared axis shows differences in learning across datasets. Figure 2 reports held-out accuracy.")

page("Compression effects across 48 matched pairs")
img(tmp/"paired.png",490,212)
p("Figure 4. Each protocol is paired with its own dense parent. Boxes cover the middle half of pairs. The horizontal bars inside the boxes show medians. Values above 1 on the right indicate a smaller serialized weight file.")
summary=[["Protocol","Median change (pp)","Median size ratio","Within 1 pp or improved","At least 92%"]]
for i,(ds,rs) in enumerate(zip(deltas,ratios),2):
    summary.append([f"T{i}",f"{st.median(ds):+.2f}",f"{st.median(rs):.2f}x",str(sum(x>=-1-1e-9 for x in ds)),str(sum(acc(d,m,i)>=92 for d,m in pairs))])
table(summary,[65,103,100,132,76],8)
p("Each summary has 48 equally weighted model-dataset pairs. Accuracy change is compressed minus dense. Size ratio is dense bytes divided by compressed bytes. These are descriptive comparisons from one recorded scratch seed per cell. Variation across datasets and architectures does not quantify uncertainty across training seeds.")
p("T2 to T3 describes the addition of static INT8 at a common nominal pruning target. T3 to T4 increases that target from 30% to 50%. T5 changes both layer allocation and precision, so the combined difference cannot isolate either contribution.")
p("Serialized weights quantify the stored checkpoint payload. Hardware flash footprint also depends on the runtime, executable and packaging. Each target device needs separate measurements.")

page("CIFAR-10 transfer learning and T4 evaluation")
table([["Configuration","Test accuracy","Weights","Batch-1 median"],["Dense FP32","94.77%","8.77 MiB","4.510 ms"],["Dense FP16","94.74%","4.43 MiB","5.486 ms"],["40% unstructured FP16","92.27%","4.43 MiB","5.506 ms"]],[180,100,86,111])
img(transfer/"latency-accuracy.png",490,298)
p("Figure 5. Accuracy and latency on Kaggle Tesla T4. The runs use the same frozen transfer checkpoint and all 10,000 official CIFAR-10 test examples.")
p("Dense FP16 roughly halved weight storage while adding 0.976 ms to the observed median relative to dense FP32. At 40% unstructured pruning, the dense FP16 serialization retained the same rounded file size. The recorded 40% structured FP16 result fell to 10.00%, illustrating the accuracy cost of this zero-shot channel removal recipe.")
p(link("results/mobilenetv2-transfer-compression-kaggle-t4/results.md","T4 protocol, all measured variants and raw latency evidence"))

page("Layer sensitivity and optimizer screening")
img(figures/"mnist-layer-sensitivity.png",475,205)
p("Figure 6. MobileNetV2 MNIST validation probes at the recorded pruning settings. The probe reports layer-level sensitivity and does not supply an independent test estimate.")
img(screen/"convergence.png",470,183)
p("Figure 7. Ten-optimizer screening on 18 previously measured MobileNetV2 CIFAR-10 candidates. Five seeds and 660 catalogue lookups per seed produced 33,000 recorded lookups. Repeated lookups reused measured scores.")
p("The screening used validation accuracy, latency and size. The small catalogue and repeated best score across algorithms limit ranking conclusions. The broader optimizer factorial benchmark requires separate execution and verification.")

page("Pareto trade-offs and measurement boundaries")
img(screen/"pareto.png",475,245)
p("Figure 8. Projection of the exact screening catalogue Pareto set. Marker size represents model bytes. The catalogue excludes energy.")
table([["Evidence area","What the verified results support"],["Accuracy and size","All 240 five-table cells"],["Latency and training telemetry","Selected runs, with hardware and batch settings recorded"],["Physical edge and whole-device energy","Require actual deployment and whole-device measurements"],["Carbon and break-even","Require comparable energy, intensity and inventory inputs"]],[174,303],8.4)
p("GPU board telemetry has a narrower boundary than whole-device energy. Operational carbon equals energy in kWh multiplied by an electricity intensity in kg CO2e/kWh. A carbon break-even count requires dividing added upfront emissions by per-inference emissions avoided when that saving is positive. This report presents no numerical life-cycle or edge-device claims.")
p("The five-table campaign evaluates frozen structured compression. Distillation, activation buffer reuse, operator fusion, adaptive runtime gains, INT4 deployment, and the expanded optimizer campaign require their own evidence before research claims.")
p("Sources and audit trail","Heading2")
p(" | ".join([link("results/verified-five-tables/all-datasets-five-tables.csv","Master CSV"),link("results/verified-five-tables/verified-results-240-measured.xlsx","Excel workbook"),link("notebooks/verified-five-tables.ipynb","Executed notebook"),link("docs/results-index.md","Evidence index"),link("results/mobilenetv2-ten-optimizer-screening/results.md","Optimizer methodology")]))

for start in range(0,8,2):
    page(f"Appendix {start//2+1} | Per-dataset results")
    p("Each entry shows held-out test accuracy (%) and serialized weights (MiB), in that order. The master CSV preserves original precision, test counts, and evidence identifiers.")
    for d in datasets[start:start+2]:
        p(d,"Heading2")
        table([["Architecture","T1","T2","T3","T4","T5"]]+[[m]+[f"{acc(d,m,t):.2f} / {size(d,m,t):.3f}" for t in range(1,6)] for m in models],[108,76,76,76,76,76],8.3)

def footer(canvas,doc):
    canvas.setStrokeColor(colors.HexColor("#cbd7e4"))
    canvas.line(45,43,550,43)
    canvas.setFont("Helvetica",8)
    canvas.setFillColor(colors.HexColor("#425977"))
    canvas.drawString(45,30,"CNN BENCHMARK  |  VERIFIED RESEARCH REPORT")
    canvas.drawRightString(550,30,str(doc.page))

doc=SimpleDocTemplate(str(out/"cnn-optimization-research-report.pdf"),pagesize=(595.28,841.89),leftMargin=43,rightMargin=43,topMargin=39,bottomMargin=56,title="CNN Optimization Benchmark: Verified Research Report",author="CNN Benchmark Research Project")
doc.build(story,onFirstPage=footer,onLaterPages=footer)
