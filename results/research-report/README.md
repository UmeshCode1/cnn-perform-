# CNN benchmark research package

[Download the PDF](https://raw.githubusercontent.com/UmeshCode1/cnn-perform-/main/results/research-report/cnn-optimization-research-report.pdf) · [Download the Excel workbook](https://raw.githubusercontent.com/UmeshCode1/cnn-perform-/main/results/research-report/cnn-research-evidence.xlsx) · [Download the provenance CSV](https://raw.githubusercontent.com/UmeshCode1/cnn-perform-/main/results/research-report/experiment-provenance.csv)

If GitHub's PDF preview is blank, open the [PDF file page](cnn-optimization-research-report.pdf) and choose **Download raw file**. Open the downloaded copy in your PDF reader. The release file is 150 pages and approximately 6.5 MB. Compare its SHA-256 hash with [SHA256SUMS](SHA256SUMS) to verify the transfer.

## PDF reading guide

| Pages | Contents |
|---|---|
| 1–10 | Protocol, workflow, accuracy, compression trade-offs, and dataset summaries |
| 11–21 | Kaggle notebook index and per-result evidence for all eight datasets |
| 22–29 | Transfer compression, optimizer outcomes, the Pareto archive, and layer sensitivity |
| 30–69 | Five tables per dataset using the requested column layout |
| 70–117 | Profiles for each of the 48 dataset–architecture pairs |
| 118–127 | Ten optimizer screening profiles with seed-level outcomes |
| 128–150 | Original figures extracted from saved executed notebook outputs |

## Find a source record

1. Filter the **Verified Results** Excel tab by dataset, architecture, and protocol.
2. Open the result JSON URL to inspect its metrics, configuration, and provenance. The [provenance CSV](experiment-provenance.csv) includes the record's SHA-256 digest.
3. Use the Kaggle link when one is available. The register links 162 results to 35 notebooks. Private Kaggle output can require owner sign-in.
4. Use the [master table workbook](../verified-five-tables/verified-results-240-measured.xlsx) for dataset tabs and charts, or the [executed notebook](../../notebooks/verified-five-tables.ipynb) for saved analysis.

## Measurement scope

The five-table study contains 240 measured cells with a 20-epoch scratch baseline and four compression protocols. The MobileNetV2 transfer study reached 94.77% CIFAR-10 test accuracy under its own initialization and training schedule. All ten optimizer profiles describe the recorded MobileNetV2 CIFAR-10 screening campaign. The broader 480-combination optimizer campaign, whole-device power, physical edge deployment, and life-cycle totals retain their separate evidence status. See the [research data index](../../docs/results-index.md) for the full source map.
