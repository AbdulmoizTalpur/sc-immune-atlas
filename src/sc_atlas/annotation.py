"""Cell annotation: Leiden clustering, marker dotplot, CellTypist, agreement eval.

Implements CONTRACT.md §4.4 (Lane 4). Every function keeps the exact signature
declared there. Optional (tier-3) CellTypist degrades to a logged warning and a
no-op; the ImportError never escapes this module.
"""

from __future__ import annotations

import logging

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scanpy as sc
from anndata import AnnData
from sklearn.metrics import adjusted_rand_score, silhouette_score

from sc_atlas.config import PipelineConfig, optional_import

logger = logging.getLogger("sc_atlas.annotation")


def run_leiden(adata: AnnData, cfg: PipelineConfig) -> None:
    """Multi-resolution Leiden clustering with silhouette-based resolution choice.

    For each r in cfg.annotation.resolutions: sc.tl.leiden(..., key_added=f'leiden_r{r}',
    neighbors_key=uns['best_neighbors_key'], flavor='igraph', n_iterations=2, directed=False,
    random_state=cfg.random_seed). The chosen resolution maximizes the silhouette score
    computed on adata.obsm[best_embedding]; ties resolve to the middle resolution; if no
    silhouette can be computed (e.g. a single cluster) the middle resolution wins.
    Sets obs['leiden'] and uns['leiden_resolution'].
    """
    neighbors_key = adata.uns.get("best_neighbors_key")
    if not neighbors_key:
        logger.warning(
            "[sc_atlas] uns['best_neighbors_key'] absent; falling back to 'neighbors'"
        )
        neighbors_key = "neighbors"

    embedding = adata.uns.get("best_embedding")
    if embedding is None:
        logger.warning(
            "[sc_atlas] uns['best_embedding'] absent; using 'X_pca' for silhouette"
        )
        embedding = "X_pca"
    elif embedding not in adata.obsm:
        logger.warning(
            "[sc_atlas] obsm['%s'] (uns['best_embedding']) absent; using 'X_pca' "
            "for silhouette",
            embedding,
        )
        embedding = "X_pca"

    resolutions = list(cfg.annotation.resolutions)
    for r in resolutions:
        sc.tl.leiden(
            adata,
            resolution=r,
            neighbors_key=neighbors_key,
            key_added=f"leiden_r{r}",
            flavor="igraph",
            n_iterations=2,
            directed=False,
            random_state=cfg.random_seed,
        )

    scores: dict[float, float | None] = {}
    for r in resolutions:
        labels = adata.obs[f"leiden_r{r}"].to_numpy()
        try:
            scores[r] = float(
                silhouette_score(np.asarray(adata.obsm[embedding]), labels)
            )
        except Exception as exc:  # single cluster etc. — contracted fallback
            logger.warning(
                "[sc_atlas] silhouette failed at resolution %s (%s); "
                "resolution excluded from the choice",
                r,
                exc,
            )
            scores[r] = None

    usable = {
        r: s for r, s in scores.items() if s is not None and np.isfinite(s)
    }
    if usable:
        best_score = max(usable.values())
        tied = sorted(r for r, s in usable.items() if s == best_score)
    else:
        tied = []
    if tied:
        # ties -> middle value among the tied resolutions
        chosen = tied[(len(tied) - 1) // 2]
    else:
        # silhouette unusable -> middle resolution
        sorted_res = sorted(resolutions)
        chosen = sorted_res[(len(sorted_res) - 1) // 2]
        logger.warning(
            "[sc_atlas] no silhouette score could be computed; "
            "using middle resolution %s",
            chosen,
        )

    adata.obs["leiden"] = pd.Categorical(
        adata.obs[f"leiden_r{chosen}"].astype(str).to_numpy()
    )
    adata.uns["leiden_resolution"] = float(chosen)
    logger.info(
        "[sc_atlas] leiden resolutions %s -> chosen %s (silhouettes: %s)",
        resolutions,
        chosen,
        scores,
    )


def plot_marker_dotplot(adata: AnnData, cfg: PipelineConfig) -> None:
    """Marker dotplot (fig 04) over obs['leiden'], restricted to present markers.

    Absent markers are logged and dropped; never raises on absent markers.
    """
    requested = list(cfg.annotation.markers)
    markers = [m for m in requested if m in adata.var_names]
    dropped = [m for m in requested if m not in adata.var_names]
    if dropped:
        logger.warning(
            "[sc_atlas] markers absent from var_names (dropped from dotplot): %s",
            dropped,
        )
    if not markers:
        logger.warning(
            "[sc_atlas] dotplot skipped: none of the requested markers is "
            "present in adata.var_names"
        )
        return

    dp = sc.pl.dotplot(
        adata,
        markers,
        groupby="leiden",
        standard_scale="var",
        show=False,
        return_fig=True,
    )
    out = _figures_dir(cfg) / "04_marker_dotplot.png"
    dp.savefig(str(out), dpi=150)
    plt.close("all")
    logger.info("[sc_atlas] wrote %s", out)


def run_celltypist(adata: AnnData, cfg: PipelineConfig) -> None:
    """Guarded tier-3 CellTypist annotation; sets celltypist_label/_majority.

    Skips (one warning, no-op) when cfg.annotation.run_celltypist is False or
    the celltypist import fails.
    """
    if not cfg.annotation.run_celltypist:
        logger.warning("[sc_atlas] celltypist skipped: run_celltypist is false")
        return
    celltypist = optional_import("celltypist")
    if celltypist is None:
        logger.warning(
            "[sc_atlas] celltypist skipped: package 'celltypist' is not installed"
        )
        return

    pred = celltypist.annotate(
        adata, model=cfg.annotation.celltypist_model, majority_voting=True
    )
    adata.obs["celltypist_label"] = pd.Categorical(
        pred.predicted_labels["predicted_labels"].astype(str).to_numpy()
    )
    adata.obs["celltypist_majority"] = pd.Categorical(
        pred.predicted_labels["majority_voting"].astype(str).to_numpy()
    )
    logger.info("[sc_atlas] celltypist annotation stored in obs")


def evaluate_annotation(adata: AnnData, cfg: PipelineConfig) -> None:
    """ARI + row-normalized confusion matrix of clusters vs author cell_type (fig 05).

    Panel 1: obs['leiden'] vs obs['cell_type']; panel 2 (only when CellTypist
    ran): obs['celltypist_majority'] vs obs['cell_type']. Rows = true cell_type,
    columns = clusters/predictions, counts normalized by row.
    """
    y_true = adata.obs["cell_type"].astype(str).to_numpy()
    panels: list[tuple[str, np.ndarray]] = [
        ("leiden", adata.obs["leiden"].astype(str).to_numpy())
    ]
    if "celltypist_majority" in adata.obs:
        panels.append(
            ("celltypist_majority", adata.obs["celltypist_majority"].astype(str).to_numpy())
        )

    fig, axes = plt.subplots(
        1, len(panels), figsize=(7 * len(panels), 6), squeeze=False
    )
    for ax, (name, y_pred) in zip(axes[0], panels):
        ari = adjusted_rand_score(y_true, y_pred)
        print(f"[sc_atlas] ARI ({name} vs cell_type): {ari:.4f}")
        logger.info("[sc_atlas] ARI (%s vs cell_type): %.4f", name, ari)
        conf = pd.crosstab(y_true, y_pred, normalize="index")
        im = ax.imshow(conf.to_numpy(), aspect="auto", cmap="Blues", vmin=0, vmax=1)
        for i in range(conf.shape[0]):
            for j in range(conf.shape[1]):
                val = conf.iloc[i, j]
                if val > 0:
                    ax.text(
                        j,
                        i,
                        f"{val:.2f}",
                        ha="center",
                        va="center",
                        fontsize=7,
                    )
        ax.set_xticks(range(conf.shape[1]))
        ax.set_xticklabels(conf.columns, rotation=90, fontsize=8)
        ax.set_yticks(range(conf.shape[0]))
        ax.set_yticklabels(conf.index, fontsize=8)
        ax.set_xlabel(name)
        ax.set_ylabel("cell_type")
        ax.set_title(f"{name} vs cell_type (ARI={ari:.4f})")
    fig.colorbar(im, ax=axes[0], shrink=0.7, label="row fraction")

    out = _figures_dir(cfg) / "05_annotation_agreement.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info("[sc_atlas] wrote %s", out)


def annotate(adata: AnnData, cfg: PipelineConfig) -> None:
    """Orchestrator: run_leiden -> plot_marker_dotplot -> run_celltypist
    -> evaluate_annotation (CONTRACT.md §4.4)."""
    run_leiden(adata, cfg)
    plot_marker_dotplot(adata, cfg)
    run_celltypist(adata, cfg)
    evaluate_annotation(adata, cfg)


def _figures_dir(cfg: PipelineConfig):
    """Create (if needed) and return the configured figures directory."""
    from pathlib import Path

    figdir = Path(cfg.paths.figures_dir)
    figdir.mkdir(parents=True, exist_ok=True)
    return figdir
