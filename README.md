# sc-immune-atlas

Multi-donor single-cell RNA-seq integration & pseudobulk differential-expression
pipeline, built on scanpy/anndata with optional Harmony, scVI, CellTypist,
PyDESeq2 and Enrichr stages.

A small **toy PBMC dataset** (`data/toy_pbmc.h5ad`, 600 cells × 500 genes,
6 donors, negative-binomial counts with planted batch effects, MT spikes and 30
true DE genes) is committed so the whole pipeline runs end-to-end out of the box.
The same pipeline has been run end-to-end on a **real public COVID-19 PBMC
dataset** — see [Results on real data](#results-on-real-data).

## Overview

The pipeline (run via the `sc-atlas` CLI) executes these stages in order:

1. **Load** — toy or real (CZ CELLxGENE) h5ad; raw counts go into the immutable
   `layers["counts"]` slot.
2. **QC** — per-donor MAD filtering on library size / detected genes / MT
   fraction, hard MT cap at 15%, Scrublet doublet detection.
3. **Integration** — HVG selection (seurat_v3), PCA, plus optional Harmony and
   scVI embeddings; scib-metrics benchmarking picks the best representation.
4. **Annotation** — multi-resolution Leiden clustering (silhouette-selected),
   marker dotplots, optional CellTypist; ARI/confusion evaluation.
5. **Differential expression** — pseudobulk per (donor, cell type) +
   PyDESeq2 (with donor-level covariates), compared against a naive cell-level
   Wilcoxon test.
6. **Enrichment** — Enrichr (MSigDB Hallmark / Reactome) on upregulated DEGs.

## Results on real data

**Dataset.** [Wilk et al. 2021](https://doi.org/10.1038/s41591-020-0944-y) COVID-19
PBMC, pulled from CZ CELLxGENE collection `b99d7006`: **13 donors — 7 COVID-19 /
6 healthy**, subsampled to **1,600 cells/donor = 20,800 cells**. After QC:
**18,557 cells × 16,672 genes**. DE target is **classical monocyte**, design
`~disease + sex`.

### Integration benchmark

Batch/bio scores from `figures/integration_benchmark.csv` (higher is better for
all columns except `batch_asw`, where lower is better):

| Embedding | batch ASW ↓ | iLISI ↑ | cell-type ASW ↑ | cLISI ↑ | isolated labels ↑ | bio ↑ | batch ↑ | overall ↑ |
|---|---|---|---|---|---|---|---|---|
| unintegrated | 0.451 | 0.218 | 0.553 | 0.975 | 0.354 | 0.627 | 0.335 | 0.481 |
| Harmony | 0.435 | 0.321 | 0.549 | 0.967 | 0.285 | 0.601 | 0.378 | 0.489 |

Harmony clearly **improves batch mixing** (iLISI +0.102, overall +0.008) while
**essentially preserving cell-type conservation** (cell-type ASW −0.004,
cLISI −0.007) — the desired trade-off for downstream pseudobulk DE.

### Annotation & differential expression

- **Annotation:** Leiden vs. author annotations ARI = **0.5522** at resolution 0.4.
- **DE:** pseudobulk PyDESeq2 yields **267 DEGs (208 up / 59 down)** vs **277**
  from a naive cell-level Wilcoxon. On this dataset the naive test inflates the
  count only mildly (+3.7%); pseudobulk is still the methodologically sound
  choice — it respects donor-level replication, avoids pseudoreplication, and
  allows proper covariate modeling. `figures/deg_comparison.csv` records both counts.

Top hits (classical monocytes, COVID vs. healthy; all up-regulated unless noted),
log2 fold-changes reported from the seed-42 rerun: DYSF ≈3.0 (padj ≈1.7e-21),
S100A8 ≈2.1, PLAC8 ≈2.8, PIM1 ≈2.9, CLU ≈6.1, NIBAN1 ≈2.0, SELL ≈1.9,
VCAN ≈1.1, FCGR1BP ≈2.5, FCGR1A ≈2.5; top down-regulated: ZFP36L2 ≈−1.5,
IER2 ≈−1.4, HLA-DRB1 ≈−1.5, MS4A7 ≈−1.3.

### Pathway enrichment

Hallmark **Interferon Alpha Response**, **Interferon Gamma Response**,
Cholesterol Homeostasis, Complement, IL-2/STAT5, mTORC1 and IL-6/JAK/STAT3;
Reactome **Interferon Alpha/Beta Signaling**. (Reported from the seed-42 rerun:
Interferon Alpha Response padj ≈2.9e-22 with 22/97 genes, Interferon Gamma
Response ≈2.8e-23 with 29/200, Reactome Interferon Alpha/Beta ≈2.9e-16 with
17/72.) This is the canonical severe-COVID monocyte interferon/complement
signature.

The full DE table and the Enrichr results are not committed as CSVs but
regenerate deterministically via
`sc-atlas run --config configs/pipeline_config_wilk.yaml`.

### Figures

![QC metrics](figures/01_qc_metrics.png)
*QC violins of library size, detected genes and MT% before vs. after filtering.*

![Unintegrated UMAP](figures/02_umap_unintegrated.png)
*Unintegrated PCA UMAP colored by donor and disease.*

![Integration comparison](figures/03_umap_integration_comparison.png)
*UMAPs of each embedding (unintegrated / Harmony) colored by donor and cell type.*

![Marker dotplot](figures/04_marker_dotplot.png)
*Canonical marker expression per Leiden cluster.*

![Annotation agreement](figures/05_annotation_agreement.png)
*ARI and row-normalized confusion matrix vs. author annotations.*

![Volcano](figures/06_volcano_pseudobulk.png)
*Pseudobulk PyDESeq2 volcano plot with significance thresholds.*

![Pathway enrichment](figures/07_pathway_enrichment.png)
*Enrichr dotplot of upregulated-DEG Hallmark/Reactome pathways.*

### Reproducing the real-data run

The full run is driven by a dedicated, committed config:

```bash
sc-atlas run --config configs/pipeline_config_wilk.yaml
```

Exactly **8 keys** differ from the toy config `configs/pipeline_config.yaml`:

- `data.source` — `toy` → `cxg`
- `data.n_cells_per_donor` — 2500 → 1600 (13 donors ⇒ ~20.8k cells)
- `qc.min_cells_per_gene` — 10 → 20 (avoids a seurat_v3 loess singularity on
  ultra-sparse genes in donor C6)
- `de.target_cell_type` — `Monocyte` → `classical monocyte`
- `de.group_case` — `disease` → `COVID-19`
- `de.group_control` — `healthy` → `normal`
- `de.covariates` — `["sex", "age"]` → `["sex"]` (age absent in this dataset)
- `paths.processed_file` — `atlas_processed.h5ad` → `wilk_processed.h5ad`

`raw_path`, `backed`, `donors` and `n_donors` are unchanged (already
`data/raw/pbmc.h5ad`, `true`, `null`). Every other stage reuses the same
defaults.

CI does **not** need the real h5ad: it runs the same code path on the committed
toy dataset, so the pipeline stays green without downloads or network access.

### Honest caveats

The benchmark values above are the **contracted sklearn fallback heuristics** —
`scib-metrics` is an optional extra and was not installed on the host that
produced them. Scrublet includes a plausibility guard that falls back to
no-calling when per-donor batches are too small. The `age` covariate was
unavailable in this dataset, so the DE design uses `sex` only. Finally, the
raw-count artifact was rebuilt from the standard CELLxGENE asset's `raw.X`
with gene symbols restored from `feature_name` (the dedicated `RAW_H5AD` asset
returns HTTP 403).

## Install

**pip (editable, recommended for development):**

```bash
python -m pip install -e ".[test]"      # core + pytest + harmonypy + pydeseq2
```

**conda (full tier-1 stack + pip extras):**

```bash
conda env create -f environment.yml
conda activate sc-immune-atlas
```

**Docker (tier 1 + tier 2, ideal on Windows for the full integration stack):**

```bash
docker build -t sc-immune-atlas .
docker run --rm -v "$PWD/data:/app/data" -v "$PWD/figures:/app/figures" \
    sc-immune-atlas run --config configs/pipeline_config.yaml
```

## Dependency tiers

| Tier | Packages | Notes |
|---|---|---|
| 1 — core (always installed) | numpy, scipy, pandas, anndata, scanpy, scikit-learn, matplotlib, python-igraph, leidenalg, scikit-misc, PyYAML, typer | Everything the default pipeline needs; scikit-misc is required for seurat_v3 HVGs. |
| 2 — integration extras | harmonypy, scib-metrics | pip-installable everywhere; scib-metrics is jax-based — often impractical on **native Windows**, where the benchmark stage degrades to a warning and the pipeline continues. |
| 3 — heavy/optional | scvi-tools, pydeseq2, gseapy, celltypist | All guarded behind config flags / import checks; pydeseq2 is light and IS installed in CI. |

**Windows caveat:** on native Windows the fully-supported path is tier 1 + 2
(minus scib-metrics) + pydeseq2. `run_scvi`, `run_benchmark`, `run_celltypist`
and `run_enrichment` all degrade to logged warnings; the pipeline still produces
figures 01–06 and exits 0. For the full stack use WSL, the conda env, or the
Docker image.

## Quickstart

```bash
pip install -e ".[test]"
sc-atlas run --config configs/pipeline_config.yaml
```

This runs the entire pipeline on the committed toy dataset in a couple of
minutes (CPU only) and writes all outputs below.

## Expected outputs

All figures land in `figures/` (configurable via `paths.figures_dir`); the
processed atlas is written to `data/processed/atlas_processed.h5ad`.

| File | Description |
|---|---|
| `01_qc_metrics.png` | Violin plots of library size / detected genes / MT% before vs after QC filtering. |
| `02_umap_unintegrated.png` | UMAP of the unintegrated PCA, colored by donor and disease. |
| `03_umap_integration_comparison.png` | UMAPs of each embedding (unintegrated / Harmony / scVI) colored by donor and cell type. |
| `04_marker_dotplot.png` | Canonical marker expression per Leiden cluster. |
| `05_annotation_agreement.png` | ARI + row-normalized confusion matrices vs author annotation (and CellTypist if enabled). |
| `06_volcano_pseudobulk.png` | Pseudobulk DE volcano plot with significance thresholds. |
| `07_pathway_enrichment.png` | Enrichr dotplot of upregulated-DEG pathways (requires network). |
| `integration_benchmark.csv` | scib-metrics batch/bio scores per embedding and the chosen best. |
| `deg_comparison.csv` | DEG counts: pseudobulk PyDESeq2 vs naive Wilcoxon. |

## Regenerating the toy data

```bash
python scripts/generate_toy_data.py            # -> data/toy_pbmc.h5ad (seed 42)
python scripts/generate_toy_data.py --out data/toy_pbmc.h5ad --seed 42
```

The generator is deterministic for a given seed; `data/toy_pbmc.h5ad` is
committed (< 5 MB, gzip). Ground truth lives in `var`:
`gene_class` (`marker`/`mt`/`ribo`/`hb`/`de`/`background`), `marker_of`, and
`is_true_de` (GENE0001..GENE0030 are upregulated in Monocytes of the disease
donors).

## Pointing at a real CZ CELLxGENE dataset

Edit the `data:` section of `configs/pipeline_config.yaml`:

```yaml
data:
  source: "cxg"                    # switch from "toy"
  raw_path: "data/raw/pbmc.h5ad"   # your downloaded h5ad
  backed: true                      # memory-friendly backed read
  donors: null                      # explicit donor_id list, or ...
  n_donors: 8                       # ... first N donors by sorted donor_id
  n_cells_per_donor: 2500           # stratified subsample per donor
```

The CXG path loads in backed mode, subsamples deterministically per donor
(`n_cells_per_donor` cap, seeded), pulls the result into memory, validates that
raw integer counts exist, and coerces `donor_id` / `disease` / `cell_type`
(required) plus `sex` / `age` (optional, used as DE covariates) to categoricals.

## Enabling optional stages

Flip these flags in `configs/pipeline_config.yaml` (each gracefully skips with
a warning if the dependency is missing):

```yaml
integration:
  run_scvi: true        # requires scvi-tools (pip install -e ".[heavy]")
  run_benchmark: true   # requires scib-metrics

annotation:
  run_celltypist: true  # downloads the Immune_All_Low.pkl model on first run

enrichment:
  run_enrichment: true   # gseapy Enrichr; needs network access
```

Install all optional dependencies at once with `pip install -e ".[all]"`.

## Configuration & reproducibility

- All tunables live in `configs/pipeline_config.yaml`; unknown keys are
  rejected, missing keys fall back to documented defaults.
- Every stochastic step (PCA, neighbors, UMAP, Leiden, scVI) is seeded from the
  single `random_seed` key (default 42) — reruns are deterministic.
