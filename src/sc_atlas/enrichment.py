"""Pathway enrichment (tier-3, guarded) for the sc-immune-atlas pipeline.

Implements CONTRACT.md §4.6: up_regulated_genes, run_enrichr (gseapy,
guarded), plot_enrichment_dotplot (fig 07), run_enrichment orchestrator.
"""

from __future__ import annotations

import logging
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from sc_atlas.config import PipelineConfig, optional_import

logger = logging.getLogger("sc_atlas.enrichment")

FIGURE_NAME = "07_pathway_enrichment.png"
MIN_GENES = 5


def up_regulated_genes(de_res: pd.DataFrame, cfg: PipelineConfig) -> list[str]:
    """Genes with padj < cfg.de.fdr_max and log2fc > cfg.de.lfc_threshold, sorted by padj."""
    if de_res is None or len(de_res) == 0:
        return []
    df = de_res
    padj = pd.to_numeric(df["padj"], errors="coerce")
    lfc = pd.to_numeric(df["log2fc"], errors="coerce")
    mask = (padj < cfg.de.fdr_max) & (lfc > cfg.de.lfc_threshold)
    sig = df.loc[mask.fillna(False)].copy()
    sig["__padj"] = padj.loc[sig.index]
    sig = sig.sort_values("__padj", ascending=True, na_position="last")
    return list(sig.index.astype(str))


def run_enrichr(genes: list[str], cfg: PipelineConfig) -> pd.DataFrame | None:
    """Guarded tier-3 gseapy enrichr. Returns combined results frame or None."""
    if not cfg.enrichment.run_enrichment:
        logger.warning("[sc_atlas] enrichment skipped: run_enrichment is false")
        return None
    gseapy = optional_import("gseapy")
    if gseapy is None:
        logger.warning("[sc_atlas] enrichment skipped: gseapy not installed")
        return None
    if len(genes) < MIN_GENES:
        logger.warning(
            "[sc_atlas] enrichment skipped: only %d up-regulated genes (<%d)",
            len(genes), MIN_GENES,
        )
        return None
    try:
        enr = gseapy.enrichr(
            gene_list=genes,
            gene_sets=list(cfg.enrichment.libraries),
            organism="human",
            outdir=None,
        )
    except Exception as exc:  # network failures, timeouts, bad gene sets
        logger.warning("[sc_atlas] enrichr failed (skipped): %s", exc)
        return None
    if enr is None or enr.results is None or len(enr.results) == 0:
        logger.warning("[sc_atlas] enrichr returned no results (skipped)")
        return None
    res = enr.results
    logger.info(
        "[sc_atlas] enrichr returned %d terms across %d libraries",
        len(res), len(cfg.enrichment.libraries),
    )
    return res


def plot_enrichment_dotplot(enr: pd.DataFrame, cfg: PipelineConfig) -> None:
    """Top 10 terms per library by combined score -> 07_pathway_enrichment.png."""
    fig_dir = Path(cfg.paths.figures_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)
    out = fig_dir / FIGURE_NAME

    df = enr.copy()
    df["Gene_set"] = df["Gene_set"].astype(str)
    df["Term"] = df["Term"].astype(str)
    df["Adjusted P-value"] = pd.to_numeric(df["Adjusted P-value"], errors="coerce")
    df["Combined Score"] = pd.to_numeric(df["Combined Score"], errors="coerce")
    df = df.dropna(subset=["Adjusted P-value"])

    top = (
        df.sort_values("Combined Score", ascending=False, na_position="last")
        .groupby("Gene_set", group_keys=False)
        .head(10)
    )
    if len(top) == 0:
        logger.warning("[sc_atlas] enrichment dotplot skipped: no plottable terms")
        plt.close("all")
        return

    top = top.copy()
    top["-log10(adj p)"] = -np.log10(top["Adjusted P-value"].clip(lower=1e-300))

    max_p = top["-log10(adj p)"].max()
    n_terms = top.groupby("Gene_set").size()
    n_rows = int(n_terms.sum())
    fig_h = max(4.0, 0.4 * n_rows + 2.0)
    fig_w = max(8.0, 10.0 if max_p > 10 else 8.0)

    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    sns.scatterplot(
        data=top,
        y="Term",
        x="-log10(adj p)",
        size="Combined Score",
        hue="Gene_set",
        ax=ax,
        sizes=(20, 200),
        palette="deep",
    )
    ax.axvline(-np.log10(max(cfg.de.fdr_max, 1e-300)), ls="--", lw=0.8, color="grey")
    ax.set_xlabel("-log10(adjusted p-value)")
    ax.set_ylabel("")
    ax.set_title("Enrichment of up-regulated DEGs (top 10 terms per library)")
    ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left", frameon=False)
    fig.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info("[sc_atlas] saved %s", out)


def run_enrichment(de_res: pd.DataFrame | None, cfg: PipelineConfig) -> pd.DataFrame | None:
    """Orchestrator: None/empty de_res -> warning, return None."""
    if de_res is None or len(de_res) == 0:
        logger.warning("[sc_atlas] enrichment skipped: no pseudobulk DE results")
        return None
    genes = up_regulated_genes(de_res, cfg)
    logger.info("[sc_atlas] %d up-regulated genes for enrichment", len(genes))
    enr = run_enrichr(genes, cfg)
    if enr is not None and len(enr) > 0:
        plot_enrichment_dotplot(enr, cfg)
    else:
        logger.warning("[sc_atlas] enrichment dotplot skipped: no enrichr results")
    return enr
