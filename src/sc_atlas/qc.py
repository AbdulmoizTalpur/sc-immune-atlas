"""Quality control for sc-immune-atlas.

Per-donor scaled-MAD filtering of counts / detected-genes / mitochondrial
percentage, guarded doublet detection via scanpy's built-in Scrublet, and the
QC violin figure (01_qc_metrics.png).
"""

from __future__ import annotations

import logging
from pathlib import Path

import anndata as ad
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scanpy as sc
import seaborn as sns

from sc_atlas.config import PipelineConfig

logger = logging.getLogger("sc_atlas.qc")

MAD_SCALE = 1.4826
MIN_DONOR_CELLS = 20


def annotate_gene_groups(adata: ad.AnnData) -> None:
    """var['mt'] / var['ribo'] / var['hb'] boolean flags."""
    names = pd.Index(adata.var_names).str.upper()
    adata.var["mt"] = names.str.startswith("MT-")
    adata.var["ribo"] = names.str.startswith("RPS") | names.str.startswith("RPL")
    adata.var["hb"] = names.str.match(r"^HB[^P]")


def compute_qc_metrics(adata: ad.AnnData) -> None:
    """scanpy QC metrics incl. log1p and mt/ribo/hb percentages."""
    sc.pp.calculate_qc_metrics(
        adata, qc_vars=["mt", "ribo", "hb"], log1p=True, percent_top=[20], inplace=True
    )


def _scaled_mad(x: np.ndarray) -> float:
    med = np.median(x)
    return MAD_SCALE * np.median(np.abs(x - med))


def qc_masks(adata: ad.AnnData, cfg) -> pd.Series:
    """Per-donor scaled-MAD QC; writes and returns obs['qc_pass'].

    A cell fails if log1p_total_counts or log1p_n_genes_by_counts fall outside
    median ± nmads_log*MAD, or pct_counts_mt exceeds median + nmads_mt*MAD,
    or pct_counts_mt exceeds the hard cap (percent units).
    Donors with < 20 cells fall back to global median/MAD (with warning).
    """
    donors = adata.obs["donor_id"].astype(str)
    obs = adata.obs
    cols = ["log1p_total_counts", "log1p_n_genes_by_counts", "pct_counts_mt"]
    for c in cols:
        if c not in obs.columns:
            raise ValueError(f"[sc_atlas] QC metric column missing: {c}")

    small_donors = [d for d, n in donors.value_counts().items() if n < MIN_DONOR_CELLS]
    if small_donors:
        logger.warning(
            "[sc_atlas] qc_masks: donors %s have < %d cells; "
            "falling back to global median/MAD",
            small_donors,
            MIN_DONOR_CELLS,
        )

    qc_pass = pd.Series(True, index=adata.obs_names, dtype=bool)

    def _stats(frame: pd.DataFrame) -> dict[str, tuple[float, float]]:
        return {
            c: (float(np.median(frame[c])), _scaled_mad(frame[c].to_numpy()))
            for c in cols
        }

    def _fails(frame: pd.DataFrame, stats: dict[str, tuple[float, float]]) -> pd.Series:
        faults = pd.Series(False, index=frame.index)
        for c in ("log1p_total_counts", "log1p_n_genes_by_counts"):
            med, mad = stats[c]
            faults |= (frame[c] < med - cfg.qc.nmads_log * mad) | (
                frame[c] > med + cfg.qc.nmads_log * mad
            )
        med_mt, mad_mt = stats["pct_counts_mt"]
        faults |= frame["pct_counts_mt"] > med_mt + cfg.qc.nmads_mt * mad_mt
        faults |= frame["pct_counts_mt"] > cfg.qc.mt_hard_cap * 100.0
        return faults

    obs_f = obs[cols].astype(float)
    # CONTRACT §4.2: donors with < 20 cells are evaluated against the GLOBAL
    # median/MAD computed over ALL cells; every other donor uses its own stats.
    global_stats = _stats(obs_f)

    for donor, sub in obs_f.groupby(donors):
        stats = global_stats if donor in small_donors else _stats(sub)
        fails = _fails(sub, stats)
        qc_pass.loc[fails.index[fails.to_numpy(dtype=bool)]] = False

    adata.obs["qc_pass"] = qc_pass
    return qc_pass


def run_scrublet(adata: ad.AnnData, cfg) -> None:
    """Guarded Scrublet via sc.pp.scrublet; never raises. All-False fallback."""
    if not cfg.qc.run_scrublet:
        logger.warning("[sc_atlas] scrublet skipped: run_scrublet=False")
        adata.obs["doublet_score"] = 0.0
        adata.obs["predicted_doublet"] = False
        return
    # scanpy 1.12: expected_doublet_rate=None is NOT a legal "auto" value (it
    # propagates into Scrublet's Bayesian score as rho and crashes with
    # ``float * NoneType``). "Auto" means: omit the parameter and let scanpy
    # use its default (0.05). Only pass it when the config sets a real rate.
    expected = cfg.qc.scrublet_expected_rate
    scrublet_kwargs = {}
    if expected is not None:
        scrublet_kwargs["expected_doublet_rate"] = expected
    try:
        sc.pp.scrublet(
            adata,
            batch_key="donor_id",
            random_state=cfg.random_seed,
            **scrublet_kwargs,
        )
        if "doublet_score" not in adata.obs:
            adata.obs["doublet_score"] = 0.0
        if "predicted_doublet" not in adata.obs:
            adata.obs["predicted_doublet"] = False
        adata.obs["doublet_score"] = adata.obs["doublet_score"].fillna(0.0).astype(float)
        adata.obs["predicted_doublet"] = (
            adata.obs["predicted_doublet"].fillna(False).astype(bool)
        )
        # Plausibility guard (CONTRACT §12.6: tiny per-donor batches make
        # scrublet's automatic threshold unstable). If the predicted-doublet
        # fraction is grossly above the expected rate, the call is treated as
        # failed -> contracted all-False fallback.
        eff_rate = expected if expected is not None else 0.05
        frac = float(np.mean(adata.obs["predicted_doublet"].to_numpy(dtype=bool)))
        if frac > max(0.20, 4.0 * eff_rate):
            logger.warning(
                "[sc_atlas] scrublet results discarded: predicted doublet "
                "fraction %.2f far exceeds expected rate %.2f (unstable auto "
                "threshold on small per-donor batches); falling back to no "
                "doublet calls",
                frac,
                eff_rate,
            )
            adata.obs["doublet_score"] = 0.0
            adata.obs["predicted_doublet"] = False
    except Exception as exc:  # noqa: BLE001 — tiny per-donor batches are expected to fail
        logger.warning("[sc_atlas] scrublet skipped: %s (%s)", type(exc).__name__, exc)
        adata.obs["doublet_score"] = 0.0
        adata.obs["predicted_doublet"] = False


def plot_qc_violins(adata: ad.AnnData, cfg) -> None:
    """3x2 seaborn violin figure; must run BEFORE filtering. Saves 01_qc_metrics.png."""
    metrics = ["log1p_total_counts", "log1p_n_genes_by_counts", "pct_counts_mt"]
    titles = ["log1p total counts", "log1p n genes", "% counts MT"]
    pass_mask = adata.obs["qc_pass"].to_numpy(dtype=bool)
    fig, axes = plt.subplots(3, 2, figsize=(10, 9))
    for row, (metric, title) in enumerate(zip(metrics, titles)):
        for col, (mask, panel) in enumerate(
            [(np.ones(len(adata), dtype=bool), "all cells"), (pass_mask, "qc_pass==True")]
        ):
            ax = axes[row, col]
            vals = adata.obs.loc[mask, metric].to_numpy(dtype=float)
            sns.violinplot(y=vals, ax=ax, color="#4c72b0", cut=0, inner="quartile")
            ax.set_title(f"{title} — {panel}")
            ax.set_xlabel("")
            ax.set_ylabel(title if col == 0 else "")
    fig.suptitle("QC metrics (per-cell)")
    fig.tight_layout()
    out = Path(cfg.paths.figures_dir)
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "01_qc_metrics.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def run_qc(adata: ad.AnnData, cfg) -> ad.AnnData:
    """QC orchestrator: gene flags -> metrics -> qc_pass -> scrublet -> figure ->
    filter cells (qc_pass & ~predicted_doublet) -> filter genes. In place."""
    if "donor_id" not in adata.obs.columns:
        raise ValueError("[sc_atlas] run_qc requires obs['donor_id']")

    annotate_gene_groups(adata)
    compute_qc_metrics(adata)
    qc_masks(adata, cfg)
    run_scrublet(adata, cfg)
    plot_qc_violins(adata, cfg)

    keep = adata.obs["qc_pass"].to_numpy(dtype=bool) & ~(
        adata.obs["predicted_doublet"].to_numpy(dtype=bool)
    )
    n_cells_before = adata.n_obs
    # scanpy 1.12 sc.pp.filter_cells has no `mask` parameter; subset instead.
    adata._inplace_subset_obs(adata.obs_names[keep])
    logger.info(
        "[sc_atlas] QC removed %d / %d cells (qc_pass & ~predicted_doublet)",
        n_cells_before - adata.n_obs,
        n_cells_before,
    )

    n_genes_before = adata.n_vars
    sc.pp.filter_genes(adata, min_cells=cfg.qc.min_cells_per_gene)
    logger.info(
        "[sc_atlas] QC removed %d / %d genes (min_cells=%d)",
        n_genes_before - adata.n_vars,
        n_genes_before,
        cfg.qc.min_cells_per_gene,
    )
    return adata
