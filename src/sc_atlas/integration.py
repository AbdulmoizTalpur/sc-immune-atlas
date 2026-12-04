"""Integration stage: normalization, HVG selection, PCA, neighbors/UMAP embeddings,
optional Harmony / scVI batch correction, embedding benchmarking and figure output.

Contract: CONTRACT.md section 4.3 (sc-immune-atlas). Owned by Lane 3.

Deviations / notes (flagged per lane brief and CONTRACT section 12):
- ``benchmark_embeddings``: when ``scib-metrics`` is installed it is used exactly as
  contracted. When scib-metrics is absent (the case on native Windows and on the
  CPU CI path) this module does NOT return ``None``; instead it computes a
  contracted fallback with tier-1 scikit-learn only: batch ASW, cell-type ASW
  (silhouette, scaled to [0, 1]), a kNN-graph implementation of iLISI/cLISI
  (Korsunsky et al. definition) and a simplified isolated-labels F1. This is the
  deviation sanctioned by the Lane 3 brief ("compute batch ASW + cell-type ASW +
  silhouette with plain sklearn as a contracted-fallback"); it guarantees that
  ``figures/integration_benchmark.csv`` and the best-embedding decision are always
  produced (CONTRACT section 12.4: metrics that fail are emitted as NaN, the CSV
  and the decision are still produced). When ``cfg.integration.run_benchmark`` is
  false the contract's strict skip (one warning + ``None``) applies unchanged.
- ``sc.tl.umap`` has no ``key_added``: the move-rename trick (``X_umap`` ->
  ``X_umap_<name>``) is the sanctioned pattern (CONTRACT section 12.3) and is used
  immediately after every ``sc.tl.umap`` call.
- ``run_harmony``: the contracted call is ``sc.external.pp.harmony_integrate``.
  With harmonypy 0.1.0 (installed here) scanpy's wrapper fails with a shape
  ValueError, because 0.1.0 returns ``Z_corr`` as (n_obs, n_pcs) while the
  wrapper assumes the >=0.1.9 (n_pcs, n_obs) orientation. On that specific
  error this module falls back to calling ``harmonypy.run_harmony`` directly
  with identical semantics (basis X_pca, batch 'donor_id', max_iter_harmony=20,
  random_state=cfg.random_seed per CONTRACT section 2.3). The contracted scanpy
  call remains the primary path on harmonypy >= 0.1.9 (e.g. CI).
- ``compute_unintegrated``: scanpy 1.12 stores an explicit
  ``key_added='neighbors'`` under obsp keys ``neighbors_connectivities`` /
  ``neighbors_distances``, which ``sc.tl.umap`` / ``sc.tl.leiden`` with
  ``neighbors_key='neighbors'`` cannot resolve. Omitting ``key_added`` resolves
  to the identical public keys (uns['neighbors'], obsp['connectivities'] /
  ['distances']) and works; this is the closest faithful behavior.
- ``run_pca`` uses ``mask_var='highly_variable'`` (available in the pinned scanpy
  range). A closest-faithful fallback per CONTRACT section 12.2 (HVG-subset PCA +
  reassigning ``obsm['X_pca']`` to the full object) is retained for older scanpy.
"""

from __future__ import annotations

import inspect
import logging
import warnings
from pathlib import Path

import anndata as ad
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scanpy as sc
from sklearn.metrics import silhouette_score
from sklearn.neighbors import NearestNeighbors

from sc_atlas.config import optional_import

logger = logging.getLogger("sc_atlas.integration")

# scanpy>=1.13 exposes pca(mask_var=...); older versions need the section 12.2 fallback.
_PCA_HAS_MASK_VAR = "mask_var" in inspect.signature(sc.pp.pca).parameters

# short benchmark name -> representation key (CONTRACT section 2.1)
_NAME_TO_REP = {"unintegrated": "X_pca", "harmony": "X_pca_harmony", "scvi": "X_scVI"}
# representation key -> neighbors key_added
_REP_TO_NEIGHBORS = {
    "X_pca": "neighbors",
    "X_pca_harmony": "harmony_neighbors",
    "X_scVI": "scvi_neighbors",
}

_BENCHMARK_COLUMNS = [
    "embedding",
    "batch_asw",
    "ilisi",
    "celltype_asw",
    "clisi",
    "isolated_labels",
    "bio_score",
    "batch_score",
    "overall_score",
]

# k for the kNN graph used by the fallback LISI metrics
_LISI_K = 15


# ---------------------------------------------------------------------------
# Step helpers (CONTRACT section 4.3)
# ---------------------------------------------------------------------------


def normalize_log1p(adata: ad.AnnData, target_sum: float = 1e4) -> None:
    """From layers['counts']: normalize_total(target_sum) + log1p -> layers['log1p_norm']
    (float32) AND overwrites adata.X with the same matrix (CONTRACT section 2.2).
    layers['counts'] is never modified.

    Raises ValueError if layers['counts'] is missing.
    """
    if "counts" not in adata.layers:
        raise ValueError(
            "[sc_atlas] normalize_log1p requires layers['counts'] "
            "(created by data_loader.validate_counts); it is missing"
        )
    counts = adata.layers["counts"]
    # dtype conversion always allocates a new matrix: layers['counts'] stays untouched
    tmp = ad.AnnData(X=counts.astype(np.float32))
    sc.pp.normalize_total(tmp, target_sum=target_sum)
    sc.pp.log1p(tmp)
    norm = tmp.X.astype(np.float32)
    adata.X = norm
    adata.layers["log1p_norm"] = norm
    logger.info(
        "[sc_atlas] normalize_log1p: X and layers['log1p_norm'] overwritten with "
        "log1p(normalize_total(counts, target_sum=%s)) (float32)",
        target_sum,
    )


def select_hvgs(adata: ad.AnnData, n_top_genes: int, batch_key: str = "donor_id") -> None:
    """Batch-aware seurat_v3 HVG selection on the raw counts layer (scikit-misc, tier 1).

    If n_top_genes >= n_vars it is clamped to n_vars with a warning (all genes are then
    flagged highly_variable).
    """
    if n_top_genes >= adata.n_vars:
        logger.warning(
            "[sc_atlas] select_hvgs: n_top_genes (%s) >= n_vars (%s); clamping to n_vars",
            n_top_genes,
            adata.n_vars,
        )
        n_top_genes = adata.n_vars
    try:
        sc.pp.highly_variable_genes(
            adata,
            layer="counts",
            flavor="seurat_v3",
            n_top_genes=n_top_genes,
            batch_key=batch_key,
            subset=False,
        )
    except ValueError as exc:  # pragma: no cover - defensive, see CONTRACT section 12.1
        if n_top_genes == adata.n_vars and "n_top_genes" in str(exc):
            logger.warning(
                "[sc_atlas] select_hvgs: scanpy rejected n_top_genes == n_vars; "
                "marking every gene highly_variable"
            )
            adata.var["highly_variable"] = True
        else:
            raise
    logger.info(
        "[sc_atlas] select_hvgs: %s/%s genes flagged highly_variable (seurat_v3, batch_key=%s)",
        int(adata.var["highly_variable"].sum()),
        adata.n_vars,
        batch_key,
    )


def run_pca(adata: ad.AnnData, n_comps: int, seed: int) -> None:
    """PCA on the highly-variable genes of the log1p-normalized data -> obsm['X_pca']."""
    if _PCA_HAS_MASK_VAR:
        sc.pp.pca(
            adata,
            n_comps=n_comps,
            mask_var="highly_variable",
            random_state=seed,
        )
    else:  # pragma: no cover - scanpy>=1.13 pinned, kept per CONTRACT section 12.2
        mask = np.asarray(adata.var["highly_variable"], dtype=bool)
        sub = adata[:, mask].copy()
        sc.pp.pca(sub, n_comps=n_comps, random_state=seed)
        adata.obsm["X_pca"] = sub.obsm["X_pca"]
        if "pca" in sub.uns:
            adata.uns["pca"] = sub.uns["pca"]
        logger.info("[sc_atlas] run_pca: used the HVG-subset fallback path (no mask_var)")
    logger.info("[sc_atlas] run_pca: obsm['X_pca'] shape %s (seed=%s)", adata.obsm["X_pca"].shape, seed)


def _move_umap(adata: ad.AnnData, dest: str) -> None:
    """Move obsm['X_umap'] -> obsm[dest] (CONTRACT section 12.3 move-rename trick)."""
    adata.obsm[dest] = adata.obsm.pop("X_umap")


def compute_unintegrated(adata: ad.AnnData, n_neighbors: int, seed: int) -> None:
    """Neighbors + UMAP on X_pca -> uns/obsp key 'neighbors', obsm['X_umap_unintegrated'].

    Note (scanpy 1.12 quirk, flagged per CONTRACT section 12.1): the contract quotes
    ``key_added='neighbors'``; however with an *explicit* key_added='neighbors' scanpy
    1.12 stores the graph under obsp['neighbors_connectivities'/'neighbors_distances'],
    which ``sc.tl.umap`` / ``sc.tl.leiden`` (neighbors_key='neighbors') then cannot
    resolve (KeyError). Omitting ``key_added`` resolves to the identical public
    result keys (uns['neighbors'], obsp['connectivities'/'distances']) and works.
    """
    sc.pp.neighbors(
        adata,
        n_neighbors=n_neighbors,
        use_rep="X_pca",
        random_state=seed,
    )
    sc.tl.umap(adata, neighbors_key="neighbors", random_state=seed)
    _move_umap(adata, "X_umap_unintegrated")


# ---------------------------------------------------------------------------
# Plotting helpers
# ---------------------------------------------------------------------------


def _category_colors(n: int) -> list:
    cmap = plt.get_cmap("tab20")
    return [cmap(i % 20) for i in range(n)]


def _scatter_by_category(ax, coords: np.ndarray, values, title: str) -> None:
    vals = pd.Series(values).astype(str).to_numpy()
    cats = list(pd.unique(vals))
    for cat, color in zip(cats, _category_colors(len(cats))):
        mask = vals == cat
        ax.scatter(
            coords[mask, 0],
            coords[mask, 1],
            s=5,
            color=color,
            label=str(cat),
            alpha=0.8,
            linewidths=0,
        )
    ax.set_title(title, fontsize=10)
    ax.set_xlabel("UMAP1", fontsize=8)
    ax.set_ylabel("UMAP2", fontsize=8)
    ax.legend(fontsize=6, markerscale=2, loc="best", frameon=False)
    ax.tick_params(labelsize=7)


def _figure_dir(cfg) -> Path:
    out = Path(cfg.paths.figures_dir)
    out.mkdir(parents=True, exist_ok=True)
    return out


def plot_umap_unintegrated(adata: ad.AnnData, cfg) -> None:
    """1x2 panel: X_umap_unintegrated colored by donor_id and by disease.
    Saves 02_umap_unintegrated.png (dpi=150, bbox_inches='tight')."""
    if "X_umap_unintegrated" not in adata.obsm:
        logger.warning(
            "[sc_atlas] plot_umap_unintegrated skipped: obsm['X_umap_unintegrated'] missing"
        )
        return
    coords = np.asarray(adata.obsm["X_umap_unintegrated"])
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    _scatter_by_category(axes[0], coords, adata.obs["donor_id"], "Unintegrated - donor_id")
    _scatter_by_category(axes[1], coords, adata.obs["disease"], "Unintegrated - disease")
    fig.tight_layout()
    out = _figure_dir(cfg)
    fig.savefig(out / "02_umap_unintegrated.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info("[sc_atlas] plot_umap_unintegrated: wrote %s", out / "02_umap_unintegrated.png")


def plot_integration_comparison(adata: ad.AnnData, cfg) -> None:
    """Rows = present embeddings among (X_umap_unintegrated, X_umap_harmony, X_umap_scvi),
    cols = colored by donor_id / cell_type. Saves 03_umap_integration_comparison.png.

    Must handle any subset of embeddings being present.
    """
    embeddings = [
        key
        for key in ("X_umap_unintegrated", "X_umap_harmony", "X_umap_scvi")
        if key in adata.obsm
    ]
    if not embeddings:
        logger.warning(
            "[sc_atlas] plot_integration_comparison skipped: no UMAP embeddings present"
        )
        return
    fig, axes = plt.subplots(len(embeddings), 2, figsize=(11, 4.5 * len(embeddings)), squeeze=False)
    for row, key in enumerate(embeddings):
        coords = np.asarray(adata.obsm[key])
        label = key[len("X_umap_") :]
        _scatter_by_category(axes[row][0], coords, adata.obs["donor_id"], f"{label} - donor_id")
        _scatter_by_category(axes[row][1], coords, adata.obs["cell_type"], f"{label} - cell_type")
    fig.tight_layout()
    out = _figure_dir(cfg)
    fig.savefig(out / "03_umap_integration_comparison.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info(
        "[sc_atlas] plot_integration_comparison: wrote %s (%s rows)",
        out / "03_umap_integration_comparison.png",
        len(embeddings),
    )


# ---------------------------------------------------------------------------
# Harmony / scVI (guarded tiers 2 / 3)
# ---------------------------------------------------------------------------


def run_harmony(adata: ad.AnnData, cfg) -> None:
    """Guarded tier-2 Harmony integration (CONTRACT section 4.3).

    harmonypy missing -> one warning + return. Otherwise:
    sc.external.pp.harmony_integrate(adata, 'donor_id', basis='X_pca',
    adjusted_basis='X_pca_harmony', max_iter_harmony=20) -> obsm['X_pca_harmony'];
    neighbors(use_rep='X_pca_harmony', key_added='harmony_neighbors') and
    UMAP -> obsm['X_umap_harmony'].
    """
    harmonypy = optional_import("harmonypy")
    if harmonypy is None:
        logger.warning("[sc_atlas] run_harmony skipped: harmonypy is not installed")
        return
    try:
        # contracted call (CONTRACT section 4.3); random_state is forwarded to
        # harmonypy.run_harmony via **kwargs per section 2.3 (seeded KMeans init).
        sc.external.pp.harmony_integrate(
            adata,
            "donor_id",
            basis="X_pca",
            adjusted_basis="X_pca_harmony",
            max_iter_harmony=20,
            random_state=cfg.random_seed,
        )
    except ValueError as exc:
        # harmonypy 0.1.0 returns Z_corr as (n_obs, n_pcs); scanpy's wrapper assumes
        # the >=0.1.9 orientation and assigns Z_corr.T -> ValueError. Closest
        # faithful behavior (CONTRACT section 12.1): run harmonypy directly with
        # identical semantics and store Z_corr in its native orientation.
        if "incorrect shape" not in str(exc):
            raise
        logger.warning(
            "[sc_atlas] run_harmony: sc.external.pp.harmony_integrate is incompatible "
            "with harmonypy %s (Z_corr orientation); calling harmonypy.run_harmony "
            "directly with identical semantics",
            getattr(harmonypy, "__version__", "unknown"),
        )
        ho = harmonypy.run_harmony(
            adata.obsm["X_pca"],
            adata.obs,
            "donor_id",
            max_iter_harmony=20,
            random_state=cfg.random_seed,
        )
        adata.obsm["X_pca_harmony"] = np.asarray(ho.Z_corr)
    sc.pp.neighbors(
        adata,
        n_neighbors=cfg.integration.n_neighbors,
        use_rep="X_pca_harmony",
        random_state=cfg.random_seed,
        key_added="harmony_neighbors",
    )
    sc.tl.umap(adata, neighbors_key="harmony_neighbors", random_state=cfg.random_seed)
    _move_umap(adata, "X_umap_harmony")
    logger.info("[sc_atlas] run_harmony: obsm['X_pca_harmony'] and obsm['X_umap_harmony'] written")


def run_scvi(adata: ad.AnnData, cfg) -> None:
    """Guarded tier-3 scVI integration (CONTRACT section 4.3).

    Skips (one warning, return) if not cfg.integration.run_scvi OR the scvi import
    fails. Otherwise trains scvi.model.SCVI on the HVG subset (counts layer,
    donor_id batch), writes obsm['X_scVI'] on the FULL adata (rows align) plus
    scvi_neighbors and obsm['X_umap_scvi'].
    """
    if not cfg.integration.run_scvi:
        logger.warning("[sc_atlas] run_scvi skipped: integration.run_scvi is false")
        return
    scvi = optional_import("scvi")
    if scvi is None:
        logger.warning("[sc_atlas] run_scvi skipped: scvi-tools is not installed")
        return
    hvg = adata[:, adata.var["highly_variable"]].copy()
    scvi.settings.seed = cfg.random_seed
    scvi.model.SCVI.setup_anndata(hvg, layer="counts", batch_key="donor_id")
    model = scvi.model.SCVI(hvg, n_latent=cfg.integration.scvi_n_latent)
    model.train(
        max_epochs=cfg.integration.scvi_max_epochs,
        accelerator="cpu",
    )
    # latent is per-cell -> rows align with the full (unsubsetted) adata
    adata.obsm["X_scVI"] = np.asarray(model.get_latent_representation(), dtype=np.float32)
    sc.pp.neighbors(
        adata,
        n_neighbors=cfg.integration.n_neighbors,
        use_rep="X_scVI",
        random_state=cfg.random_seed,
        key_added="scvi_neighbors",
    )
    sc.tl.umap(adata, neighbors_key="scvi_neighbors", random_state=cfg.random_seed)
    _move_umap(adata, "X_umap_scvi")
    logger.info("[sc_atlas] run_scvi: obsm['X_scVI'] and obsm['X_umap_scvi'] written")


# ---------------------------------------------------------------------------
# Benchmarking (guarded tier-2; sklearn fallback clearly flagged)
# ---------------------------------------------------------------------------


def _safe_metric(name: str, fn) -> float:
    """Run one metric; any failure -> NaN + warning (CONTRACT section 12.4)."""
    try:
        return float(fn())
    except Exception as exc:  # noqa: BLE001 - section 12.4 explicitly wants NaN on any error
        logger.warning(
            "[sc_atlas] benchmark metric '%s' failed (%s: %s); emitting NaN",
            name,
            type(exc).__name__,
            exc,
        )
        return float("nan")


def _lisi_values(X: np.ndarray, cats: np.ndarray, k: int = _LISI_K) -> np.ndarray:
    """Per-cell local inverse Simpson's index over a kNN graph (Korsunsky et al. 2019).

    Fallback implementation used only when scib-metrics is unavailable.
    """
    n = X.shape[0]
    k = min(k, n - 1)
    codes, uniq = pd.factorize(cats)
    if len(uniq) < 1 or k < 1:
        return np.full(n, np.nan)
    nn = NearestNeighbors(n_neighbors=k + 1).fit(X)
    dist, idx = nn.kneighbors(X)
    neigh_codes = codes[idx[:, 1:]]  # drop self
    weights = 1.0 / np.maximum(dist[:, 1:], 1e-10)
    w_sum = weights.sum(axis=1)
    simpson = np.zeros(n)
    for g in range(len(uniq)):
        p_g = np.where(neigh_codes == g, weights, 0.0).sum(axis=1) / w_sum
        simpson += p_g**2
    return 1.0 / simpson


def _ilisi(X: np.ndarray, batches: np.ndarray, k: int = _LISI_K) -> float:
    """iLISI scaled to [0, 1], higher = better batch mixing (fallback)."""
    n_groups = len(pd.unique(batches))
    if n_groups < 2:
        return float("nan")
    vals = _lisi_values(X, batches, k)
    if np.isnan(vals).all():
        return float("nan")
    raw = float(np.nanmean(vals))
    return float(np.clip((raw - 1.0) / (n_groups - 1.0), 0.0, 1.0))


def _clisi(X: np.ndarray, labels: np.ndarray, k: int = _LISI_K) -> float:
    """cLISI scaled to [0, 1], higher = better label conservation (fallback)."""
    n_groups = len(pd.unique(labels))
    if n_groups < 2:
        return float("nan")
    vals = _lisi_values(X, labels, k)
    if np.isnan(vals).all():
        return float("nan")
    raw = float(np.nanmean(vals))
    return float(np.clip(1.0 - (raw - 1.0) / (n_groups - 1.0), 0.0, 1.0))


def _isolated_labels_f1(X: np.ndarray, labels: np.ndarray, k: int = _LISI_K) -> float:
    """Simplified isolated-labels F1 (fallback; documented deviation from scib).

    A label is 'isolated' when its cells' mean nearest-same-label distance exceeds
    their mean nearest-other-label distance (Korsunsky/scib definition, evaluated
    on a kNN graph). The score is the mean leave-one-out 1-NN F1 over isolated
    labels; NaN if no label is isolated.
    """
    n = X.shape[0]
    k = min(k, n - 1)
    codes, uniq = pd.factorize(labels)
    if len(uniq) < 2 or k < 1:
        return float("nan")
    nn = NearestNeighbors(n_neighbors=k + 1).fit(X)
    dist, idx = nn.kneighbors(X)
    idx = idx[:, 1:]
    dist = dist[:, 1:]
    neigh = codes[idx]
    same = neigh == codes[:, None]
    d_same = np.where(same, dist, np.inf).min(axis=1)
    d_other = np.where(~same, dist, np.inf).min(axis=1)
    isolated = [
        g for g in range(len(uniq)) if (codes == g).sum() > 0 and d_same[codes == g].mean() > d_other[codes == g].mean()
    ]
    if not isolated:
        return float("nan")
    pred = codes[idx[:, 0]]  # leave-one-out 1-NN prediction
    f1s = []
    for g in isolated:
        tp = int(((codes == g) & (pred == g)).sum())
        fp = int(((codes != g) & (pred == g)).sum())
        fn = int(((codes == g) & (pred != g)).sum())
        denom = 2 * tp + fp + fn
        f1s.append(2.0 * tp / denom if denom > 0 else 0.0)
    return float(np.mean(f1s))


def _sklearn_metric_row(X: np.ndarray, batches: np.ndarray, labels: np.ndarray) -> dict:
    """All five metrics from tier-1 scikit-learn only (contracted fallback)."""
    return {
        "batch_asw": _safe_metric("batch_asw", lambda: (silhouette_score(X, batches) + 1.0) / 2.0),
        "ilisi": _safe_metric("ilisi", lambda: _ilisi(X, batches)),
        "celltype_asw": _safe_metric("celltype_asw", lambda: (silhouette_score(X, labels) + 1.0) / 2.0),
        "clisi": _safe_metric("clisi", lambda: _clisi(X, labels)),
        "isolated_labels": _safe_metric("isolated_labels", lambda: _isolated_labels_f1(X, labels)),
    }


def _scib_metric_row(scib_metrics, X: np.ndarray, batches: np.ndarray, labels: np.ndarray):
    """Try the scib-metrics API; None -> caller falls back to sklearn metrics."""
    try:
        m = scib_metrics.metrics
        fn_batch_asw = m.silhouette_batch
        fn_ilisi = m.ilisi
        fn_ct_asw = m.silhouette_label
        fn_clisi = m.clisi
        fn_iso = m.isolated_labels_f1
    except AttributeError as exc:
        logger.warning(
            "[sc_atlas] benchmark_embeddings: scib-metrics API mismatch (%s); "
            "using sklearn fallback metrics",
            exc,
        )
        return None
    raw = {
        "batch_asw": _safe_metric("batch_asw", lambda: fn_batch_asw(X, batches, labels)),
        "ilisi": _safe_metric("ilisi", lambda: fn_ilisi(X, batches)),
        "celltype_asw": _safe_metric("celltype_asw", lambda: fn_ct_asw(X, labels)),
        "clisi": _safe_metric("clisi", lambda: fn_clisi(X, labels)),
        "isolated_labels": _safe_metric("isolated_labels", lambda: fn_iso(X, labels, batches)),
    }
    if all(np.isnan(v) for v in raw.values()):
        logger.warning(
            "[sc_atlas] benchmark_embeddings: every scib-metrics call failed; "
            "using sklearn fallback metrics"
        )
        return None
    return raw


def _finalize_scores(raw: dict) -> dict:
    """bio/batch/overall scores per CONTRACT section 4.3 (NaN-safe nanmean, section 12.4)."""
    bio_parts = [raw["celltype_asw"], raw["clisi"], raw["isolated_labels"]]
    batch_parts = [raw["batch_asw"], raw["ilisi"]]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        bio = float(np.nanmean(bio_parts)) if not np.isnan(bio_parts).all() else float("nan")
        batch = float(np.nanmean(batch_parts)) if not np.isnan(batch_parts).all() else float("nan")
    overall = 0.5 * bio + 0.5 * batch
    return {"bio_score": bio, "batch_score": batch, "overall_score": float(overall)}


def benchmark_embeddings(adata: ad.AnnData, cfg) -> pd.DataFrame | None:
    """Guarded tier-2 embedding benchmark (CONTRACT section 4.3).

    Needs cfg.integration.run_benchmark; if false -> one warning, None.
    scib-metrics present -> contracted scib metrics. scib-metrics ABSENT ->
    sklearn contracted fallback (see module docstring; flagged deviation) so the
    benchmark CSV and best-embedding decision are still produced. Any single
    metric that fails is NaN and the CSV is still written (section 12.4).
    """
    if not cfg.integration.run_benchmark:
        logger.warning("[sc_atlas] benchmark_embeddings skipped: integration.run_benchmark is false")
        return None
    scib_metrics = optional_import("scib_metrics")
    if scib_metrics is None:
        logger.warning(
            "[sc_atlas] benchmark_embeddings: scib-metrics not installed; computing the "
            "contracted sklearn fallback (batch ASW, cell-type ASW, kNN iLISI/cLISI, "
            "simplified isolated-labels F1). Values are approximate pipeline-internal "
            "heuristics, not scib-metrics reference values."
        )
    embeddings = [
        (rep, name)
        for rep, name in (("X_pca", "unintegrated"), ("X_pca_harmony", "harmony"), ("X_scVI", "scvi"))
        if rep in adata.obsm
    ]
    if not embeddings:
        logger.warning("[sc_atlas] benchmark_embeddings skipped: no embeddings present in obsm")
        return None
    batches = np.asarray(adata.obs["donor_id"].astype(str))
    labels = np.asarray(adata.obs["cell_type"].astype(str))
    rows = []
    for rep, name in embeddings:
        X = np.asarray(adata.obsm[rep], dtype=np.float64)
        raw = None if scib_metrics is None else _scib_metric_row(scib_metrics, X, batches, labels)
        if raw is None:
            raw = _sklearn_metric_row(X, batches, labels)
        row = {"embedding": name}
        row.update(raw)
        row.update(_finalize_scores(raw))
        rows.append(row)
    metrics = pd.DataFrame(rows)[_BENCHMARK_COLUMNS]
    out = _figure_dir(cfg)
    csv_path = out / "integration_benchmark.csv"
    metrics.to_csv(csv_path, index=False)
    logger.info("[sc_atlas] benchmark_embeddings: wrote %s", csv_path)
    return metrics


def pick_best_embedding(metrics: pd.DataFrame | None, adata: ad.AnnData) -> str:
    """If metrics is not None: 'X_'-prefixed rep of the row with max overall_score.
    Fallback chain otherwise: 'X_pca_harmony' if present, else 'X_scVI' if present,
    else 'X_pca'.
    """
    if metrics is not None and len(metrics) > 0:
        overall = pd.to_numeric(metrics["overall_score"], errors="coerce")
        if overall.notna().any():
            best_name = str(metrics.loc[overall.idxmax(), "embedding"])
            rep = best_name if best_name.startswith("X_") else _NAME_TO_REP.get(best_name)
            if rep is not None and rep in adata.obsm:
                return rep
            logger.warning(
                "[sc_atlas] pick_best_embedding: benchmark best '%s' not present in obsm; "
                "using the fallback chain",
                best_name,
            )
        else:
            logger.warning(
                "[sc_atlas] pick_best_embedding: all overall_score values are NaN; "
                "using the fallback chain"
            )
    for rep in ("X_pca_harmony", "X_scVI"):
        if rep in adata.obsm:
            return rep
    if "X_pca" not in adata.obsm:  # pragma: no cover - run_pca always writes it
        logger.warning("[sc_atlas] pick_best_embedding: obsm['X_pca'] missing; returning 'X_pca' anyway")
    return "X_pca"


# ---------------------------------------------------------------------------
# Orchestrator
# ---------------------------------------------------------------------------


def run_integration(adata: ad.AnnData, cfg) -> pd.DataFrame | None:
    """Orchestrator (CONTRACT section 4.3), in place; returns the benchmark df or None.

    normalize_log1p -> select_hvgs -> run_pca -> compute_unintegrated ->
    plot_umap_unintegrated -> run_harmony -> run_scvi -> benchmark_embeddings ->
    pick_best_embedding -> uns['best_embedding'] / uns['best_neighbors_key'] ->
    plot_integration_comparison.
    """
    normalize_log1p(adata, target_sum=cfg.integration.target_sum)
    select_hvgs(adata, n_top_genes=cfg.integration.n_hvgs, batch_key="donor_id")
    run_pca(adata, n_comps=cfg.integration.n_pcs, seed=cfg.random_seed)
    compute_unintegrated(adata, n_neighbors=cfg.integration.n_neighbors, seed=cfg.random_seed)
    plot_umap_unintegrated(adata, cfg)
    run_harmony(adata, cfg)
    run_scvi(adata, cfg)
    metrics = benchmark_embeddings(adata, cfg)
    best = pick_best_embedding(metrics, adata)
    adata.uns["best_embedding"] = best
    adata.uns["best_neighbors_key"] = _REP_TO_NEIGHBORS[best]
    logger.info(
        "[sc_atlas] run_integration: best_embedding=%s, best_neighbors_key=%s",
        best,
        adata.uns["best_neighbors_key"],
    )
    plot_integration_comparison(adata, cfg)
    return metrics
