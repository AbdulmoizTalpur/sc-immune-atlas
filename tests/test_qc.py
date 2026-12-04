"""QC tests (contract §9).

1. counts layer stays integer through run_qc and integration.normalize_log1p
2. high-MT cells are removed (hard cap / MAD rule)
3. per-donor MAD filtering is proven with a two-donor synthetic dataset
"""

from __future__ import annotations

from pathlib import Path

import dataclasses

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

from sc_atlas.config import load_config
from sc_atlas import data_loader, qc


@pytest.fixture()
def toy_cfg(tmp_path):
    cfg = load_config()
    if cfg.data.source != "toy":
        cfg = dataclasses.replace(
            cfg, data=dataclasses.replace(cfg.data, source="toy")
        )
    # Isolate all pipeline outputs (figures, processed artifacts) under tmp_path
    # so running the test suite never clobbers the repo's real-data artifacts.
    cfg = dataclasses.replace(
        cfg,
        paths=dataclasses.replace(
            cfg.paths,
            figures_dir=str(tmp_path / "figures"),
            processed_dir=str(tmp_path / "processed"),
            processed_file="test.h5ad",
        ),
    )
    return cfg


@pytest.fixture()
def toy_adata(toy_cfg):
    if not Path(toy_cfg.data.toy_path).exists():
        pytest.skip(f"toy data not yet generated: {toy_cfg.data.toy_path}")
    return data_loader.load_data(toy_cfg)


def _make_synthetic(n_donors: int = 2, cells_per_donor: int = 60, n_genes: int = 40,
                    seed: int = 0, mt_multiplier: int = 0,
                    mt_fraction: float = 0.1) -> ad.AnnData:
    """Small synthetic dataset: mt/ribo/hb genes included; optionally the first
    `mt_fraction` of each donor's cells get MT counts multiplied by mt_multiplier."""
    rng = np.random.default_rng(seed)
    gene_names = (
        [f"MT-{i:02d}" for i in range(5)]
        + [f"RPS{i:02d}" for i in range(5)]
        + ["HBA1", "HBB"]
        + [f"GENE{i:04d}" for i in range(n_genes - 12)]
    )
    obs_names = [f"c{d}_{j:03d}" for d in range(n_donors) for j in range(cells_per_donor)]
    X = rng.poisson(2.0, size=(len(obs_names), len(gene_names))).astype(np.int32)
    donor_ids = [f"D{d:02d}" for d in range(n_donors) for _ in range(cells_per_donor)]
    if mt_multiplier:
        n_spiked = int(cells_per_donor * mt_fraction)
        for d in range(n_donors):
            sl = slice(d * cells_per_donor, d * cells_per_donor + n_spiked)
            X[sl, :5] = (X[sl, :5].astype(np.int64) * mt_multiplier).astype(np.int32)
    adata = ad.AnnData(
        X=sp.csr_matrix(X, dtype=np.int32),
        obs=pd.DataFrame(
            {
                "donor_id": pd.Categorical(donor_ids),
                "disease": pd.Categorical(["healthy"] * len(obs_names)),
                "cell_type": pd.Categorical(["T_cell"] * len(obs_names)),
            },
            index=obs_names,
        ),
        var=pd.DataFrame(index=gene_names),
    )
    adata.layers["counts"] = sp.csr_matrix(X, dtype=np.int32)
    return adata


def test_counts_layer_stays_integer(toy_adata, toy_cfg):
    integration = pytest.importorskip("sc_atlas.integration")

    counts_before = toy_adata.layers["counts"].toarray()
    obs_before = toy_adata.obs_names

    out = qc.run_qc(toy_adata, toy_cfg)
    integration.normalize_log1p(out, toy_cfg.integration.target_sum)

    assert np.issubdtype(out.layers["counts"].dtype, np.integer)
    surviving_rows = np.asarray(obs_before.isin(out.obs_names))
    np.testing.assert_array_equal(
        out.layers["counts"].toarray(), counts_before[surviving_rows]
    )


def test_high_mt_cells_removed(toy_cfg):
    adata = _make_synthetic(mt_multiplier=20, mt_fraction=0.1)
    adata = data_loader.coerce_obs(adata)
    qc.annotate_gene_groups(adata)
    qc.compute_qc_metrics(adata)
    mask = qc.qc_masks(adata, toy_cfg)
    spiked = adata.obs_names.str.endswith(tuple(f"_{j:03d}" for j in range(6)))
    assert not mask[adata.obs_names[spiked]].any(), "spiked high-MT cells must fail QC"

    n_before = adata.n_obs
    out = qc.run_qc(adata, toy_cfg)
    assert out.n_obs < n_before
    remaining_pct = out.obs["pct_counts_mt"].max()
    assert remaining_pct <= toy_cfg.qc.mt_hard_cap * 100 + 1e-9


def test_qc_masks_per_donor(toy_cfg):
    # Donor A: high counts overall; Donor B: low counts overall.
    # The same absolute count is a mild outlier in A but typical in B:
    # per-donor MAD keeps the B cell and drops the A cell.
    adata = _make_synthetic(n_donors=2, cells_per_donor=60, mt_multiplier=0, seed=1)
    # Donor A cells: high counts; donor B cells: low counts. A cell with count
    # 20 is a low-count outlier in A but typical in B -> per-donor MAD proof.
    X = adata.X  # calculate_qc_metrics reads X
    rng = np.random.default_rng(7)
    a_cell = adata.obs_names.get_loc("c0_001")
    b_cell = adata.obs_names.get_loc("c1_001")

    X[0:60, 12:] = 150 + rng.poisson(5, size=(60, X.shape[1] - 12))
    X[a_cell, 12:] = 20  # deep low-count outlier within donor A
    X[60:120, 12:] = 20 + rng.poisson(5, size=(60, X.shape[1] - 12))
    X[b_cell, 12:] = 23  # typical value within donor B
    # pin MT counts of both probe cells to the typical value so only the
    # count magnitude (not MT noise) drives the QC decision
    X[a_cell, :5] = 2
    X[b_cell, :5] = 2

    adata = data_loader.coerce_obs(adata)
    qc.annotate_gene_groups(adata)
    qc.compute_qc_metrics(adata)
    mask = qc.qc_masks(adata, toy_cfg)

    assert not mask.iloc[a_cell], "outlier cell in donor A must fail"
    assert mask.iloc[b_cell], "equivalent-count cell in donor B must survive"
    assert "qc_pass" in adata.obs.columns
