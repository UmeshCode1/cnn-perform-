import base64
import csv
import json
import statistics as st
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
cell_style = styles['BodyText'].clone('EvidenceCell',fontSize=8,leading=9,spaceBefore=0)
styles["Normal"].fontSize=10
styles["Normal"].leading=15
styles["Heading1"].textColor=colors.HexColor("#152b46")
styles["Heading2"].textColor=colors.HexColor("#254b75")
story=[]
def p(s,style="Normal"):
    story.extend([Paragraph(s,styles[style]),Spacer(1,8)])
def table(data,widths,fs=9,padding=7):
    t=Table(data,colWidths=widths,repeatRows=1)
    t.setStyle(TableStyle([("BACKGROUND",(0,0),(-1,0),colors.HexColor("#254b75")),("TEXTCOLOR",(0,0),(-1,0),colors.white),("FONTNAME",(0,0),(-1,0),"Helvetica-Bold"),("FONTSIZE",(0,0),(-1,-1),fs),("ROWBACKGROUNDS",(0,1),(-1,-1),[colors.HexColor("#eef3f8"),colors.white]),("TOPPADDING",(0,0),(-1,-1),padding),("BOTTOMPADDING",(0,0),(-1,-1),padding)]))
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
    revision = "main" if path.startswith(("docs/", "results/research-report/")) else "1101428a23ab662e28a6765853e128b00884cbc7"
    return f'<link href="https://github.com/UmeshCode1/cnn-perform-/blob/{revision}/{path}" color="#254b75">{label}</link>'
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
p("Reading guide. Pages 2-29 cover methods, verified results, Kaggle provenance and supplementary studies. Pages 30-69 reproduce the five-table layout for every dataset. Pages 70-117 profile each model and dataset. Pages 118-127 cover the ten optimizer searches. Pages 128-150 reproduce saved notebook outputs.")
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


provenance = list(csv.DictReader((out / "experiment-provenance.csv").open(encoding="utf-8")))
assert {(r["dataset"], r["architecture"], int(r["table"]), r["official_test_accuracy"])
        for r in provenance} == {(r["dataset"], r["architecture"], int(r["table"]), r["official_test_accuracy"])
                                  for r in rows}
cloud = {}
for r in provenance:
    for slug in filter(None, r["kaggle_runs"].split(" | ")):
        cloud.setdefault(slug, []).append(r)
page("Kaggle execution and artifact verification")
p(f"The evidence index links {sum(bool(r['kaggle_runs']) for r in provenance)} of the 240 cells to {len(cloud)} Kaggle notebooks. For archived cloud bundles, the published result JSON hash matches the archived manifest. The MobileNetV2 and ResNet-18 CIFAR-10 pilot links come from their published experiment documentation.")
p("The remaining cells retain their individual result JSON links. A missing Kaggle link alone cannot establish where the job ran. Private notebook output may require signing in with the owner account.")
p("Kaggle GPU workers ran baseline batches where available. CPU notebooks handled platform-compatible compression and selected checkpointed VGG-16 runs. Each resumed stage consumed the preceding stage checkpoint after verifying its SHA-256 digest. The final stage produced the baseline bundle and the compression run recorded the source checksum.")
p("Audit trail","Heading2")
p("1. Find the dataset, architecture and protocol in the master CSV or the Excel workbook. 2. Open the linked result JSON to inspect metrics, environment and lineage. 3. For a linked cloud run, use the corresponding Kaggle output to locate original artifacts. 4. Compare the downloaded files with the manifest before reproducing a result.")
p("The Kaggle index lists notebooks associated with verified cells. Intermediate checkpoint notebooks are described as stages of a baseline and do not add result cells. Supplementary MobileNetV2 transfer and T4 notebooks are linked separately in the GitHub research index.")
p(link("docs/results-index.md","Research index and supplementary Kaggle runs"))

for offset in range(0,len(cloud),18):
    page(f"Kaggle notebook index {offset//18+1}")
    mapped = [["Kaggle output", "Dataset", "Linked cells"]]
    for slug in sorted(cloud)[offset:offset+18]:
        group=cloud[slug]
        mapped.append([Paragraph(f'<link href="https://www.kaggle.com/code/ummeshpatel/{slug}/output" color="#254b75">{slug}</link>',styles["BodyText"]),
                       ", ".join(sorted({r["dataset"] for r in group})),str(len(group))])
    table(mapped,[307,105,72],8)
    p("Counts show result cells linked to each notebook. A result may have more than one archived match.")

for dataset in datasets:
    page(f"Evidence register | {dataset}")
    p("All 30 result cells for this dataset. Accuracy is held-out. Weight values are the measured serialized byte counts. Select JSON to see the result record and Kaggle to see the linked notebook output where identified.")
    proof=[["Architecture","Table","Accuracy","Test n","Weight bytes","Evidence"]]
    for r in (row for row in provenance if row["dataset"] == dataset):
        links = f'<link href="{r["result_json_url"]}" color="#254b75">JSON</link>'
        if r["kaggle_output"]:
            url = r["kaggle_output"].split(" | ")[0]
            links += f'  <link href="{url}" color="#254b75">Kaggle</link>'
        proof.append([r["architecture"],"T"+r["table"],f'{float(r["official_test_accuracy"]):.2%}',
                      f'{int(r["test_examples"]):,}',f'{int(r["serialized_weights_bytes"]):,}',Paragraph(links,cell_style)])
    table(proof,[115,51,67,66,93,94],8,3)


def source_rows(path):
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def source_link(path, label):
    p(link(path.as_posix(), label))


def formatted(record, field, pattern, scale=1):
    value = record.get(field)
    return format(float(value)*scale, pattern) if value not in ("", None) else "n/a"


for directory, platform in ((transfer, "Kaggle Tesla T4"),
                            (root/"mobilenetv2-transfer-compression", "CPU and RTX 4050")):
    path = directory/"variants.csv"
    variants = source_rows(path)
    for start in range(0, len(variants), 22):
        page(f"Transfer compression data | {platform}")
        p(f"Rows {start+1} to {min(start+22,len(variants))} of {len(variants)}. CIFAR-10 official test accuracy. Latency is batch-1. Target and realized values use the eligible channels or weights defined by each method. GPU energy is the recorded profiling-window total in joules.")
        detail=[["Device / method","Prec.","Target","Realized","Accuracy","MiB","p50 ms","p95 ms","GPU J"]]
        for r in variants[start:start+22]:
            label=Paragraph(f'{r["device"]} / {r["method"]}',cell_style)
            detail.append([label,r["precision"],formatted(r,"target_percent",".1f")+"%",
                           formatted(r,"achieved_fraction",".1%",1),formatted(r,"test_accuracy",".2%"),
                           formatted(r,"weights_bytes",".3f",2**-20),formatted(r,"median_ms",".3f"),
                           formatted(r,"p95_ms",".3f"),formatted(r,"gpu_energy_j",".3f")])
        table(detail,[110,47,47,53,55,50,45,45,52],8,4)
        source_link(path,"Full-precision variant data")
        source_link(directory/"raw-latency.csv","Raw per-inference latency observations")

winners_path = screen/"winners.csv"
winners = source_rows(winners_path)
for start in range(0,len(winners),25):
    page("Optimizer screening | Seed-level outcomes")
    p(f"Rows {start+1} to {min(start+25,len(winners))} of {len(winners)}. The objective is the recorded screening score, with smaller values preferred. Accuracy uses the validation split. Each search used 660 catalogue lookups.")
    detail=[["Algorithm","Seed","Lookups","Candidate selected","Score","Val. acc.","p50 ms","MiB"]]
    for r in winners[start:start+25]:
        detail.append([r["algorithm"],r["seed"],r["evaluations"],Paragraph(r["candidate_id"],cell_style),
                       formatted(r,"objective",".5f"),formatted(r,"validation_accuracy",".2%"),
                       formatted(r,"latency_s",".3f",1000),formatted(r,"weights_bytes",".3f",2**-20)])
    table(detail,[58,42,45,135,60,56,52,56],8,3)
    source_link(winners_path,"Seed-level source CSV")
    source_link(screen/"convergence.csv","Full recorded convergence data")
    source_link(screen/"candidates.csv","Measured candidate catalogue")

page("Optimizer screening | Exact Pareto archive")
pareto_path=screen/"pareto.csv"
p("Each row is a nondominated measured catalogue candidate for validation error, latency and serialized weight size. Latency is shown in milliseconds. The Pareto set applies to this measured screening catalogue.")
detail=[["Candidate","Target","Realized","Prec.","Val. acc.","p50 ms","MiB"]]
for r in source_rows(pareto_path):
    detail.append([Paragraph(r["candidate_id"],cell_style),formatted(r,"target_fraction",".1%"),
                   formatted(r,"achieved_fraction",".1%"),r["precision"],formatted(r,"validation_accuracy",".2%"),
                   formatted(r,"latency_s",".3f",1000),formatted(r,"weights_bytes",".3f",2**-20)])
table(detail,[137,59,62,48,69,62,67],8,4)
source_link(pareto_path,"Full-precision Pareto CSV")

page("Layer sensitivity | MobileNetV2 on MNIST")
layer_path=root/"mnist-mobilenetv2-layer-results"/"layers.csv"
p("Each FP32 probe independently prunes an eligible block and evaluates validation accuracy. Accuracy change is measured relative to the unpruned parent. The guided ratio records the allocation selected by the guided procedure.")
detail=[["Layer","Channels","Target","Realized","Validation","Change (pp)","Guided ratio"]]
for r in source_rows(layer_path):
    detail.append([r["layer"],r["original_channels"],formatted(r,"target_ratio",".1%"),
                   formatted(r,"realized_ratio",".1%"),formatted(r,"validation_accuracy",".2%"),
                   formatted(r,"validation_accuracy_impact_pp","+.3f"),formatted(r,"guided_ratio",".1%")])
table(detail,[86,64,62,62,75,76,79],8,4)
source_link(layer_path,"Full-precision layer sensitivity CSV")

page("Raw data and reproducibility")
p("The PDF presents the complete five-table result register and the supplementary tables above. The linked machine-readable files preserve full precision, individual timing samples, epoch metrics and screening histories.")
for path,label in [
    (source/"all-datasets-five-tables.csv","240-cell master CSV"),
    (out/"experiment-provenance.csv","Per-cell Kaggle and GitHub evidence links"),
    (Path("notebooks/verified-five-tables.ipynb"),"Executed benchmark notebook"),
    (root/"mobilenetv2-cifar10-transfer"/"results.md","Transfer training results and source records"),
    (root/"mobilenetv2-transfer-compression-cpu"/"results.md","CPU compression grid and INT8 evidence"),
    (screen/"protocol.json","Optimizer screening configuration"),
    (Path("docs/experiment-evidence.md"),"Verification and reproduction commands"),
]:
    if path.is_file():
        source_link(path,label)
p("Reported accuracy, artifact size and timing come from experiment records. Missing power, physical-edge and life-cycle measurements remain unavailable. The numeric break-even equations in the methods section require measured energy and documented scenario inputs before they yield results.")



# Dataset tables follow the supplied column sequence and retain measurement status.
protocol_labels = (
    "Dense FP32 baseline", "Structured channel pruning and FP32",
    "Structured pruning and static INT8", "High-ratio structured pruning and static INT8",
    "Sensitivity-guided pruning and mixed INT8",
)
provenance_by_key = {(r["dataset"],r["architecture"],int(r["table"])): r for r in provenance}
for dataset in datasets:
    for t, label in enumerate(protocol_labels,1):
        page(f"{dataset} | Table {t}")
        p(label,"Heading2")
        detail=[["No.","Architecture","Accuracy","Power (W)","Target","Realized","Precision","MiB"]]
        for i, model in enumerate(models,1):
            r=index[dataset,model,t]
            power=formatted(r,"whole_device_power_w",".2f")
            detail.append([i,model,f"{acc(dataset,model,t):.2f}%",power,
                           f'{r["target_pruning_percent"]}%',formatted(r,"realized_channel_pruning",".2%"),
                           r["precision"],f"{size(dataset,model,t):.3f}"])
        table(detail,[29,112,60,67,47,60,73,55],8,6)
        best=max(models,key=lambda m:acc(dataset,m,t))
        smallest=min(models,key=lambda m:size(dataset,m,t))
        p(f"Within this table, {best} had the highest observed test accuracy ({acc(dataset,best,t):.2f}%). {smallest} had the smallest serialized weights ({size(dataset,smallest,t):.3f} MiB).")
        p("Power denotes whole-device watts. A missing observation is shown as n/a. Realized pruning describes the fraction recorded for eligible channels. Device-dependent execution and a single scratch seed limit direct performance and generalization claims.")
        detail=[["Architecture","Held-out n","Change vs T1 (pp)","Size ratio vs T1","Evidence"]]
        for model in models:
            r=provenance_by_key[dataset,model,t]
            detail.append([model,f'{int(r["test_examples"]):,}',f"{acc(dataset,model,t)-acc(dataset,model,1):+.2f}",
                           f"{size(dataset,model,1)/size(dataset,model,t):.2f}x",
                           Paragraph(f'<link href="{r["result_json_url"]}" color="#254b75">Result JSON</link>',cell_style)])
        table(detail,[115,92,111,111,74],8,5)

for number,(dataset,model) in enumerate(pairs,1):
    page(f"Model profile | {dataset} / {model}")
    ts=range(1,6)
    accuracies=[acc(dataset,model,t) for t in ts]
    sizes=[size(dataset,model,t) for t in ts]
    fig,axes=plt.subplots(1,2,figsize=(8.4,2.8),layout="constrained")
    labels=[f"T{t}" for t in ts]
    for ax,values,unit in zip(axes,(accuracies,sizes),("Held-out accuracy (%)","Serialized weights (MiB)")):
        ax.bar(labels,values,color=palette)
        ax.set_ylabel(unit)
        ax.grid(axis="y",alpha=.18)
    axes[0].set_ylim(0,101)
    path=tmp/f"pair-{number:02}.png"
    fig.savefig(path,dpi=145)
    plt.close(fig)
    img(path,485,205)
    p("The plots show the five observed results from the same dataset and architecture. Accuracy uses a common 0-100% axis. Size uses a zero-based axis in MiB.")
    detail=[["Protocol","Accuracy","Test n","Weights (MiB)","Change (pp)","Evidence"]]
    for t in ts:
        r=provenance_by_key[dataset,model,t]
        refs=f'<link href="{r["result_json_url"]}" color="#254b75">JSON</link>'
        if r["kaggle_output"]:
            href=r["kaggle_output"].split(" | ")[0]
            refs+=f'  <link href="{href}" color="#254b75">Kaggle</link>'
        detail.append([f"T{t}",f"{accuracies[t-1]:.2f}%",f'{int(r["test_examples"]):,}',
                       f"{sizes[t-1]:.3f}",f"{accuracies[t-1]-accuracies[0]:+.2f}",Paragraph(refs,cell_style)])
    table(detail,[66,74,65,98,98,98],8,5)
    best=max(range(1,5),key=accuracies.__getitem__)
    compact=min(range(1,5),key=sizes.__getitem__)
    p(f"Among the four compressed variants, T{best+1} had the highest measured accuracy ({accuracies[best]:.2f}%). T{compact+1} had the smallest serialized weights ({sizes[compact]:.3f} MiB). Its accuracy changed by {accuracies[compact]-accuracies[0]:+.2f} percentage points relative to T1.")

convergence=source_rows(screen/"convergence.csv")
for algorithm in ("ALO","WOA","MGO","GOA","GWO","GMO","MVO","MFO","SCA","AOA"):
    page(f"Optimizer profile | {algorithm}")
    group=[r for r in winners if r["algorithm"]==algorithm]
    assert len(group)==5
    fig,ax=plt.subplots(figsize=(8.1,3.2),layout="constrained")
    for r in group:
        seed=r["seed"]
        curve=[point for point in convergence if (point["algorithm"],point["seed"])==(algorithm,seed)]
        assert len(curve)==int(r["evaluations"])
        ax.step([int(point["evaluation"]) for point in curve],
                [float(point["best_objective"]) for point in curve],where="post",label=seed,lw=1)
    ax.set(xlabel="Measured-catalogue lookups",ylabel="Best observed objective (lower is better)",xscale="log")
    ax.legend(title="Seed",ncol=5,fontsize=8)
    ax.grid(alpha=.18)
    path=tmp/f"optimizer-{algorithm}.png"
    fig.savefig(path,dpi=150)
    plt.close(fig)
    img(path,485,236)
    detail=[["Seed","Lookups","Selected candidate","Score","Validation acc."]]
    for r in group:
        detail.append([r["seed"],r["evaluations"],Paragraph(r["candidate_id"],cell_style),formatted(r,"objective",".5f"),formatted(r,"validation_accuracy",".2%")])
    table(detail,[60,65,185,76,110],8,5)
    p(f"Mean terminal objective across the five recorded seeds was {st.mean(float(r['objective']) for r in group):.5f}. The curves reuse a catalogue of 18 measured candidates. Each algorithm profile covers MobileNetV2 and CIFAR-10 validation screening. The full 480-combination optimizer campaign remains a separate execution scope.")
    source_link(screen/"convergence.csv","Full lookup-by-lookup screening records")

notebook_paths=[
    Path("notebooks/verified-five-tables.ipynb"),
    Path("notebooks/transfer-compression-cpu-results.ipynb"),
    Path("notebooks/transfer-compression-kaggle-t4-results.ipynb"),
    Path("notebooks/layerwise-and-ablation-results.ipynb"),
    root/"mobilenetv2-cifar10-kaggle-pilot"/"executed-results.ipynb",
    root/"mobilenetv2-cifar10-transfer"/"executed-results.ipynb",
    screen/"executed-results.ipynb",
    root/"simplecnn-mnist-cpu-baseline"/"executed-results.ipynb",
]
notebook_count=0
for notebook_path in notebook_paths:
    notebook=json.loads(notebook_path.read_text(encoding="utf-8"))
    for cell_number,cell in enumerate(notebook["cells"],1):
        for output_number,output in enumerate(cell.get("outputs",[]),1):
            png=output.get("data",{}).get("image/png")
            if not png:
                continue
            notebook_count+=1
            page(f"Executed notebook output | {notebook_count:02}")
            label=(notebook_path.stem if notebook_path.parent.name=="notebooks" else notebook_path.parent.name)
            p(label.replace("-"," "),"Heading2")
            p(f"Notebook cell {cell_number}, output {output_number}. The image below comes directly from the saved executed notebook output.")
            path=tmp/f"saved-notebook-output-{notebook_count:02}.png"
            path.write_bytes(base64.b64decode("".join(png)))
            img(path,500,485)
            source_link(notebook_path,"Open the executed notebook and its saved outputs")
assert notebook_count==23


def footer(canvas,doc):
    canvas.setStrokeColor(colors.HexColor("#cbd7e4"))
    canvas.line(45,43,550,43)
    canvas.setFont("Helvetica",8)
    canvas.setFillColor(colors.HexColor("#425977"))
    canvas.drawString(45,30,"CNN BENCHMARK  |  VERIFIED RESEARCH REPORT")
    canvas.drawRightString(550,30,str(doc.page))

doc=SimpleDocTemplate(str(out/"cnn-optimization-research-report.pdf"),pagesize=(595.28,841.89),leftMargin=43,rightMargin=43,topMargin=39,bottomMargin=56,title="CNN Optimization Benchmark: Verified Research Report",author="CNN Benchmark Research Project")
doc.build(story,onFirstPage=footer,onLaterPages=footer)
