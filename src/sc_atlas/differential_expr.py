"""Pseudobulk differential expression (CONTRACT.md §4.5, Lane 4).

Pseudobulk aggregation is pure pandas/numpy (tier 1). PyDESeq2 is tier-3-guarded
via `optional_import`; a failed LFC shrinkage falls back to unshrunken LFCs
with a warning. `layers['counts']` is read but never written.
"""

from __future__ import annotations

import logging
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scanpy as sc
from anndata import AnnData
from scipy import sparse

from sc_atlas.config import PipelineConfig, optional_import

logger = logging.getLogger("sc_atlas.differential_expr")

PB_COLUMNS = ["baseMean", "log2fc", "lfcSE", "stat", "pval", "padj"]


# --------------------------------------------------------------------------- #
# Pseudobulk aggregation (pure)
# --------------------------------------------------------------------------- #


def pseudobulk_counts(
    adata: AnnData, min_cells_per_donor: int, layer: str = "counts"
) -> pd.DataFrame:
    """Sum `layers[layer]` over (donor_id, cell_type) groups.

    Groups with fewer than `min_cells_per_donor` cells are DROPPED. Returns a
    DataFrame indexed by pd.MultiIndex(names=['donor_id', 'cell_type']) with
    adata.var_names as columns and int64 values. Pure: `adata` is not modified.
    """
    if layer not in adata.layers:
        raise ValueError(f"[sc_atlas] layer '{layer}' not found in adata.layers")
    if "donor_id" not in adata.obs or "cell_type" not in adata.obs:
        raise ValueError(
            "[sc_atlas] pseudobulk_counts requires obs columns 'donor_id' and "
            f"'cell_type'; found: {sorted(map(str, adata.obs.columns))}"
        )

    donors = adata.obs["donor_id"].astype(str).to_numpy()
    cell_types = adata.obs["cell_type"].astype(str).to_numpy()
    n_cells = adata.n_obs

    sizes = (
        pd.DataFrame({"donor_id": donors, "cell_type": cell_types})
        .groupby(["donor_id", "cell_type"], observed=True, sort=True)
        .size()
    )
    keep = sizes[sizes >= min_cells_per_donor]
    kept_index = keep.index
    logger.info(
        "[sc_atlas] pseudobulk: %d/%d (donor_id, cell_type) groups kept at "
        "min_cells_per_donor=%d",
        len(kept_index),
        len(sizes),
        min_cells_per_donor,
    )

    cell_keys = pd.MultiIndex.from_arrays(
        [donors, cell_types], names=["donor_id", "cell_type"]
    )
    pos = kept_index.get_indexer(cell_keys)  # -1 for dropped groups

    mat = adata.layers[layer]
    if sparse.issparse(mat):
        mat = mat.tocsr()
    else:
        mat = sparse.csr_matrix(np.asarray(mat))
    mat = mat.astype(np.int64)

    if len(kept_index) == 0 or n_cells == 0:
        return pd.DataFrame(
            index=kept_index,
            columns=pd.Index(adata.var_names),
            dtype=np.int64,
        )

    in_kept = pos >= 0
    row_idx = pos[in_kept]
    col_idx = np.flatnonzero(in_kept)
    onehot = sparse.csr_matrix(
        (np.ones(row_idx.size, dtype=np.int64), (row_idx, col_idx)),
        shape=(len(kept_index), n_cells),
    )
    summed = onehot @ mat  # (n_kept_groups, n_genes), int64

    pb = pd.DataFrame(
        summed.toarray(),
        index=kept_index,
        columns=pd.Index(adata.var_names),
        dtype=np.int64,
    )
    return pb


def _donor_meta(obs: pd.DataFrame, covariates: list[str]) -> pd.DataFrame:
    """Donor-level metadata indexed by donor_id: 'disease' (first value per
    donor) plus each requested covariate that exists, has no NaN and (for age)
    is numeric; anything else is omitted with a warning."""
    grouped = obs.groupby("donor_id", observed=True, sort=True)
    meta = grouped["disease"].first().to_frame("disease").astype(str)
    for cov in covariates:
        if cov not in obs.columns:
            logger.warning(
                "[sc_atlas] covariate '%s' not found in obs; omitted from the "
                "DE design",
                cov,
            )
            continue
        col = obs[cov]
        if col.isna().any():
            logger.warning(
                "[sc_atlas] covariate '%s' contains NaN values; omitted from "
                "the DE design",
                cov,
            )
            continue
        per_donor = grouped[cov].first()
        if cov == "age":
            numeric = pd.to_numeric(
                pd.Series(per_donor).astype(str), errors="coerce"
            )
            if numeric.isna().any():
                logger.warning(
                    "[sc_atlas] covariate 'age' is not numeric; omitted from "
                    "the DE design"
                )
                continue
            meta["age"] = numeric.astype(float).to_numpy()
        else:
            meta[cov] = pd.Series(per_donor).astype(str).to_numpy()
    return meta


# --------------------------------------------------------------------------- #
# PyDESeq2 (guarded tier-3)
# --------------------------------------------------------------------------- #


def run_pydeseq2(
    pb: pd.DataFrame, meta: pd.DataFrame, cfg: PipelineConfig
) -> pd.DataFrame | None:
    """Pseudobulk DE with PyDESeq2 on a (donor_id, cell_type)-indexed count
    frame already subset to the target cell type.

    Requires >=2 case and >=2 control donors (else ValueError). Design is
    `~ disease` plus each available covariate (disease first). Returns the
    results indexed by gene with columns ['baseMean', 'log2fc', 'lfcSE',
    'stat', 'pval', 'padj'], or None when PyDESeq2 is unavailable.
    """
    de = cfg.de
    pydeseq2 = optional_import("pydeseq2")
    if pydeseq2 is None:
        logger.warning(
            "[sc_atlas] pydeseq2 skipped: package 'pydeseq2' is not installed"
        )
        return None
    from pydeseq2.dds import DeseqDataSet
    from pydeseq2.ds import DeseqStats

    donors = pd.Index(pb.index.get_level_values("donor_id")).astype(str)
    meta_sub = meta.loc[donors]
    labels = meta_sub["disease"].astype(str)
    n_case = int((labels == de.group_case).sum())
    n_control = int((labels == de.group_control).sum())
    if n_case < 2 or n_control < 2:
        raise ValueError(
            "[sc_atlas] insufficient donors for pseudobulk DE: "
            f"{n_case} case ('{de.group_case}') and {n_control} control "
            f"('{de.group_control}') donors after min-cell filtering "
            "(need >=2 of each)"
        )

    # metadata aligned to the pseudobulk samples
    md = pd.DataFrame(index=pd.Index(donors, name="donor_id"))
    # Categorical with the control as reference level so the tested disease
    # coefficient is a single design column (keeps lfc_shrink sign-correct).
    md["disease"] = pd.Categorical(
        labels.to_numpy(), categories=[de.group_control, de.group_case]
    )
    covariates = [c for c in meta_sub.columns if c != "disease"]
    for cov in covariates:
        values = meta_sub[cov]
        if pd.api.types.is_numeric_dtype(values):
            arr = np.asarray(values, dtype=float)
            std = arr.std()
            # pydeseq2 requires centered/scaled continuous covariates to
            # avoid overflow in the GLM fits.
            arr = (arr - arr.mean()) / (std if std > 0 else 1.0)
            md[cov] = arr
        else:
            md[cov] = pd.Categorical(
                values.astype(str).to_numpy(),
                categories=sorted(pd.unique(values.astype(str))),
            )
    design = "~disease" + "".join(f" + {c}" for c in covariates)
    logger.info("[sc_atlas] pydeseq2 design: %s", design)

    counts = pb.copy()
    counts.index = donors
    dds = DeseqDataSet(counts=counts, metadata=md, design=design, quiet=True)
    dds.deseq2()

    stats = DeseqStats(
        dds,
        contrast=["disease", de.group_case, de.group_control],
        alpha=0.05,
        quiet=True,
    )
    stats.summary()
    try:
        stats.lfc_shrink()
        logger.info("[sc_atlas] LFC shrinkage applied to the disease coefficient")
    except Exception as exc:
        logger.warning(
            "[sc_atlas] LFC shrinkage failed (%s); keeping unshrunken LFCs", exc
        )

    res = stats.results_df
    out = pd.DataFrame(
        {
            "baseMean": res["baseMean"],
            "log2fc": res["log2FoldChange"],
            "lfcSE": res["lfcSE"],
            "stat": res["stat"],
            "pval": res["pvalue"],
            "padj": res["padj"],
        },
        index=pd.Index(res.index, name="gene"),
    )
    return out[PB_COLUMNS]


# --------------------------------------------------------------------------- #
# Naive cell-level comparison
# --------------------------------------------------------------------------- #


def run_wilcoxon(adata: AnnData, cfg: PipelineConfig) -> pd.DataFrame:
    """Naive cell-level wilcoxon DE on the target cell type's cells, against
    cfg.de.group_control. Returns a gene-indexed frame with the SAME columns
    as the PyDESeq2 output (lfcSE/stat NaN; baseMean = mean normalized
    expression)."""
    de = cfg.de
    mask = adata.obs["cell_type"].astype(str).to_numpy() == de.target_cell_type
    sub = adata[mask].copy()
    sc.tl.rank_genes_groups(
        sub,
        groupby="disease",
        groups=[de.group_case],
        reference=de.group_control,
        method="wilcoxon",
    )
    rg = sub.uns["rank_genes_groups"]
    genes = np.asarray(rg["names"][de.group_case])
    lfcs = np.asarray(rg["logfoldchanges"][de.group_case], dtype=float)
    pvals = np.asarray(rg["pvals"][de.group_case], dtype=float)
    padjs = np.asarray(rg["pvals_adj"][de.group_case], dtype=float)

    X = sub.X
    if sparse.issparse(X):
        mean_expr = np.asarray(X.mean(axis=0)).ravel()
    else:
        mean_expr = np.asarray(X).mean(axis=0)
    base_mean = pd.Series(mean_expr, index=sub.var_names).reindex(genes)

    out = pd.DataFrame(
        {
            "baseMean": base_mean.to_numpy(dtype=float),
            "log2fc": lfcs,
            "lfcSE": np.nan,
            "stat": np.nan,
            "pval": pvals,
            "padj": padjs,
        },
        index=pd.Index(genes, name="gene"),
    )
    return out[PB_COLUMNS]


# --------------------------------------------------------------------------- #
# DEG tallies, comparison CSV, volcano
# --------------------------------------------------------------------------- #


def deg_counts(res: pd.DataFrame, cfg: PipelineConfig) -> int:
    """Number of genes with padj < cfg.de.fdr_max and |log2fc| > threshold
    (NaN-safe: NaNs fail both comparisons)."""
    if res is None or len(res) == 0:
        return 0
    padj = pd.to_numeric(res["padj"], errors="coerce").to_numpy(dtype=float)
    lfc = pd.to_numeric(res["log2fc"], errors="coerce").to_numpy(dtype=float)
    mask = (padj < cfg.de.fdr_max) & (np.abs(lfc) > cfg.de.lfc_threshold)
    return int(mask.sum())


def deg_comparison(
    pb_res: pd.DataFrame | None, wil_res: pd.DataFrame, cfg: PipelineConfig
) -> dict:
    """{'pseudobulk_pydesq2': n or None, 'wilcoxon_naive': n}, logged at INFO
    and written as a one-row CSV to <figures_dir>/deg_comparison.csv."""
    n_pb = None if pb_res is None else deg_counts(pb_res, cfg)
    n_wil = deg_counts(wil_res, cfg)
    out = {"pseudobulk_pydesq2": n_pb, "wilcoxon_naive": n_wil}
    logger.info(
        "[sc_atlas] DEG comparison: pseudobulk_pydesq2=%s, wilcoxon_naive=%d",
        n_pb,
        n_wil,
    )
    figdir = Path(cfg.paths.figures_dir)
    figdir.mkdir(parents=True, exist_ok=True)
    path = figdir / "deg_comparison.csv"
    pd.DataFrame([out]).to_csv(path, index=False)
    logger.info("[sc_atlas] wrote %s", path)
    return out


def plot_volcano(pb_res: pd.DataFrame, cfg: PipelineConfig) -> None:
    """Volcano plot of the pseudobulk results (fig 06): red = significant up,
    blue = significant down, gray otherwise; horizontal line at
    -log10(fdr_max); top 10 up-genes by padj labelled."""
    de = cfg.de
    lfc = pd.to_numeric(pb_res["log2fc"], errors="coerce").to_numpy(dtype=float)
    padj = pd.to_numeric(pb_res["padj"], errors="coerce").to_numpy(dtype=float)
    genes = np.asarray(pb_res.index.astype(str))

    sig = np.isfinite(padj) & (padj < de.fdr_max)
    up = sig & (lfc > de.lfc_threshold)
    down = sig & (lfc < -de.lfc_threshold)
    other = ~(up | down)

    y = -np.log10(np.clip(padj, 1e-300, 1.0))
    y[~np.isfinite(padj)] = np.nan

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.scatter(lfc[other], y[other], s=6, c="lightgray", label="not significant")
    ax.scatter(lfc[down], y[down], s=8, c="tab:blue", label="down")
    ax.scatter(lfc[up], y[up], s=8, c="tab:red", label="up")
    ax.axhline(-np.log10(de.fdr_max), color="black", lw=0.8, ls="--")
    ax.set_xlabel("log2 fold change")
    ax.set_ylabel("-log10(padj)")
    ax.set_title(
        f"Pseudobulk DE volcano ({de.target_cell_type}: "
        f"{de.group_case} vs {de.group_control})"
    )
    ax.legend(loc="upper right", fontsize=8)

    top = np.flatnonzero(up)
    if top.size:
        order = top[np.argsort(padj[top])][:10]
        for i in order:
            ax.annotate(
                genes[i],
                (lfc[i], y[i]),
                textcoords="offset points",
                xytext=(4, 4),
                fontsize=7,
            )

    figdir = Path(cfg.paths.figures_dir)
    figdir.mkdir(parents=True, exist_ok=True)
    out = figdir / "06_volcano_pseudobulk.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info("[sc_atlas] wrote %s", out)


# --------------------------------------------------------------------------- #
# Orchestrator
# --------------------------------------------------------------------------- #


def run_de(adata: AnnData, cfg: PipelineConfig) -> dict:
    """Pseudobulk + naive DE orchestration (CONTRACT.md §4.5).

    Raises ValueError when the target cell type is not present. All cell types
    are pseudobulked; the DE contrast uses only the target cell type's samples.
    """
    ct = adata.obs["cell_type"]
    categories = (
        list(ct.cat.categories) if hasattr(ct, "cat") else sorted(pd.unique(ct))
    )
    target = cfg.de.target_cell_type
    if target not in categories:
        raise ValueError(
            f"[sc_atlas] target cell type {target} not present; available: "
            f"{', '.join(map(str, categories))}"
        )

    pb = pseudobulk_counts(adata, cfg.de.min_cells_per_donor)
    meta = _donor_meta(adata.obs, cfg.de.covariates)

    pb_types = pb.index.get_level_values("cell_type").astype(str)
    if not (pb_types == target).any():
        raise ValueError(
            "[sc_atlas] insufficient donors for pseudobulk DE: no "
            f"(donor_id, '{target}') group reached "
            f"min_cells_per_donor={cfg.de.min_cells_per_donor}"
        )
    pb_target = pb.xs(target, level="cell_type")

    pb_res = run_pydeseq2(pb_target, meta, cfg)  # may be None (guarded)
    wil_res = run_wilcoxon(adata, cfg)
    if pb_res is not None:
        plot_volcano(pb_res, cfg)

    return {
        "pseudobulk": pb_res,
        "wilcoxon": wil_res,
        "comparison": deg_comparison(pb_res, wil_res, cfg),
    }
