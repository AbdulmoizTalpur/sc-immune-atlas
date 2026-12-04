"""Data loading and validation for sc-immune-atlas.

Loads the toy dataset or a real CZ CELLxGENE h5ad, guarantees integer raw
counts in ``layers["counts"]`` (int32 CSR, immutable ground truth) and coerces
the required obs columns to sorted categoricals.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp

from sc_atlas.config import PipelineConfig

logger = logging.getLogger("sc_atlas.data_loader")

REQUIRED_OBS_COLUMNS = ("donor_id", "disease", "cell_type")


def load_data(cfg: PipelineConfig) -> ad.AnnData:
    """Dispatch on cfg.data.source: 'toy' -> _load_toy; 'cxg' -> _load_cxg."""
    source = cfg.data.source
    if source == "toy":
        return _load_toy(cfg)
    if source == "cxg":
        return _load_cxg(cfg)
    raise ValueError(f"[sc_atlas] unknown data source: {source!r} (expected 'toy' or 'cxg')")


def load_h5ad(path, backed: bool = False) -> ad.AnnData:
    """Read an h5ad file; FileNotFoundError if missing. backed=True -> 'r' mode."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"[sc_atlas] file not found: {path}")
    return ad.read_h5ad(path, backed="r" if backed else None)


def coerce_obs(adata: ad.AnnData) -> ad.AnnData:
    """Require donor_id/disease/cell_type; cast them (and sex/age if present) to
    sorted categoricals. Returns the same object."""
    missing = [c for c in REQUIRED_OBS_COLUMNS if c not in adata.obs.columns]
    if missing:
        raise ValueError(
            f"[sc_atlas] missing required obs columns: {missing}; "
            f"available: {list(adata.obs.columns)}"
        )
    cols = list(REQUIRED_OBS_COLUMNS)
    for extra in ("sex", "age"):
        if extra in adata.obs.columns:
            cols.append(extra)
    for col in cols:
        values = adata.obs[col].astype(str)
        adata.obs[col] = pd.Categorical(values, categories=sorted(values.unique()))
    return adata


def validate_counts(adata: ad.AnnData) -> ad.AnnData:
    """Ensure integer raw counts exist in layers['counts'], stored as int32 CSR.

    - missing but X integer -> copy X into layers['counts']
    - float but all integral -> cast to int32 with warning
    - otherwise ValueError.
    """
    if "counts" not in adata.layers:
        X = adata.X
        if sp.issparse(X):
            is_int = np.issubdtype(X.dtype, np.integer)
            all_integral = is_int or bool(np.all(X.data == np.round(X.data)))
        else:
            is_int = np.issubdtype(np.asarray(X).dtype, np.integer)
            all_integral = is_int or bool(np.all(np.asarray(X) == np.round(np.asarray(X))))
        if not (is_int or all_integral):
            raise ValueError(
                "[sc_atlas] raw integer counts required: no layers['counts'] and "
                "X is not integral"
            )
        if not is_int:
            logger.warning("[sc_atlas] layers['counts'] absent; casting integral X to int32")
        counts = X.astype(np.int32) if sp.issparse(X) else sp.csr_matrix(np.asarray(X), dtype=np.int32)
        adata.layers["counts"] = sp.csr_matrix(counts, dtype=np.int32)
        return adata

    counts = adata.layers["counts"]
    if np.issubdtype(counts.dtype, np.integer):
        adata.layers["counts"] = sp.csr_matrix(counts, dtype=np.int32)
        return adata
    data = counts.data if sp.issparse(counts) else np.asarray(counts).ravel()
    if np.all(data == np.round(data)):
        logger.warning("[sc_atlas] layers['counts'] is float but integral; casting to int32")
        adata.layers["counts"] = sp.csr_matrix(counts, dtype=np.int32)
        return adata
    raise ValueError(
        "[sc_atlas] raw integer counts required: layers['counts'] holds "
        f"non-integral values (dtype={counts.dtype})"
    )


def subsample_per_donor(
    adata: ad.AnnData,
    n_cells_per_donor: Optional[int],
    donors: Optional[list[str]],
    n_donors: Optional[int],
    seed: int,
) -> ad.AnnData:
    """CXG path: donor selection then deterministic per-donor subsampling.

    Donor selection: explicit donors if given; else first n_donors by sorted
    donor_id; else all. Per donor sample min(n_cells_per_donor, available)
    cells via np.random.default_rng(seed), donors processed in sorted order
    so the result is deterministic.
    """
    donor_values = pd.unique(adata.obs["donor_id"].astype(str))
    if donors is not None:
        missing = [d for d in donors if d not in set(donor_values)]
        if missing:
            raise ValueError(f"[sc_atlas] donors not found in data: {missing}")
        selected = list(donors)
    else:
        sorted_donors = sorted(donor_values)
        if n_donors is not None:
            sorted_donors = sorted_donors[:n_donors]
        selected = sorted_donors

    rng = np.random.default_rng(seed)
    keep: list[str] = []
    for donor in sorted(selected):
        idx = np.asarray(adata.obs_names[adata.obs["donor_id"].astype(str) == donor])
        if n_cells_per_donor is not None and len(idx) > n_cells_per_donor:
            chosen = rng.choice(idx, size=n_cells_per_donor, replace=False)
            keep.extend(sorted(chosen.tolist()))
        else:
            keep.extend(idx.tolist())
    return adata[keep, :].copy() if not adata.isbacked else adata[keep, :]


def _load_toy(cfg: PipelineConfig) -> ad.AnnData:
    adata = load_h5ad(cfg.data.toy_path, backed=False)
    validate_counts(adata)
    coerce_obs(adata)
    return adata


def _load_cxg(cfg: PipelineConfig) -> ad.AnnData:
    adata = load_h5ad(cfg.data.raw_path, backed=cfg.data.backed)
    adata = subsample_per_donor(
        adata,
        n_cells_per_donor=cfg.data.n_cells_per_donor,
        donors=cfg.data.donors,
        n_donors=cfg.data.n_donors,
        seed=cfg.random_seed,
    )
    if adata.isbacked:
        adata = adata.to_memory()
    validate_counts(adata)
    coerce_obs(adata)
    return adata
