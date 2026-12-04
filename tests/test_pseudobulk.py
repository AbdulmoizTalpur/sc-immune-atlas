"""Pseudobulk DE tests (CONTRACT.md §9, Lane 4).

Fixtures use the toy config (`load_config()`, source "toy"). When the committed
toy h5ad has not been generated yet, an equivalent synthetic AnnData is built
in-memory (same donor/cell-type layout and ground-truth DE structure) so the
tests are pure, offline and fast either way.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from sc_atlas.config import load_config
from sc_atlas.differential_expr import pseudobulk_counts

MIN_CELLS = 20
N_GENES = 500


@pytest.fixture()
def cfg(tmp_path):
    base = load_config()  # default config: source "toy", toy_path data/toy_pbmc.h5ad
    # Redirect every pipeline output under tmp_path so tests never clobber the
    # repo's real-data figures/ or data/processed/ artifacts.
    return dataclasses.replace(
        base,
        paths=dataclasses.replace(
            base.paths,
            figures_dir=str(tmp_path / "figures"),
            processed_dir=str(tmp_path / "processed"),
            processed_file="test.h5ad",
        ),
    )


def _synthetic_adata(n_donors: int = 6, seed: int = 42) -> ad.AnnData:
    """In-memory stand-in for the §5 toy dataset (no scripts/ import)."""
    rng = np.random.default_rng(seed)
    n_cells_per_donor = {"T_cell": 35, "B_cell": 30, "Monocyte": 35}

    gene_names = (
        ["CD3D", "CD4", "CD8A", "NKG7", "GNLY", "MS4A1", "CD79A",
         "CD14", "FCGR3A", "FCER1A", "PPBP"]
        + [f"GENE{i:04d}" for i in range(1, N_GENES - 10)]
    )
    de_slice = slice(11, 41)  # GENE0001..GENE0030

    obs_rows = []
    counts_blocks = []
    for i in range(n_donors):
        donor = f"D{i + 1:02d}"
        disease = "healthy" if i < n_donors // 2 else "disease"
        base = rng.lognormal(0.5, 1.0, size=len(gene_names)).clip(min=0.05)
        for cell_type, n in n_cells_per_donor.items():
            mu = np.tile(base, (n, 1))
            # marker structure
            markers = {"T_cell": slice(0, 5), "B_cell": slice(5, 7),
                      "Monocyte": slice(7, 11)}[cell_type]
            mu[:, markers] *= 20.0
            if cell_type == "Monocyte" and disease == "disease":
                mu[:, de_slice] *= rng.uniform(1.5, 4.0, size=30)
            mu *= rng.lognormal(0.0, 0.3, size=(n, 1))
            block = rng.poisson(mu).astype(np.int32)
            counts_blocks.append(block)
            obs_rows.extend(
                {
                    "donor_id": donor,
                    "disease": disease,
                    "cell_type": cell_type,
                    "sex": "F" if i % 2 == 0 else "M",
                    "age": 25 + 5 * i,
                }
                for _ in range(n)
            )

    X = np.vstack(counts_blocks)
    obs = pd.DataFrame(obs_rows)
    for col in ["donor_id", "disease", "cell_type"]:
        obs[col] = pd.Categorical(obs[col])

    adata = ad.AnnData(
        X=X.astype(np.int32),
        obs=obs,
        var=pd.DataFrame(index=gene_names),
    )
    adata.layers["counts"] = adata.X.astype(np.int32)
    return adata


@pytest.fixture()
def adata(cfg):
    toy_path = Path(cfg.data.toy_path)
    if toy_path.exists():
        return ad.read_h5ad(toy_path)
    return _synthetic_adata()


def _counts_dense(adata: ad.AnnData) -> np.ndarray:
    mat = adata.layers["counts"]
    if sparse.issparse(mat):
        return np.asarray(mat.todense())
    return np.asarray(mat)


def test_pseudobulk_sums_match(adata):
    """Every (donor_id, cell_type) sum in the pseudobulk frame equals the
    plain-numpy row-wise sum of that group's raw counts."""
    pb = pseudobulk_counts(adata, MIN_CELLS)
    assert isinstance(pb.index, pd.MultiIndex)
    assert pb.index.names == ["donor_id", "cell_type"]

    donors = adata.obs["donor_id"].astype(str).to_numpy()
    cell_types = adata.obs["cell_type"].astype(str).to_numpy()
    counts = _counts_dense(adata)

    groups = pd.DataFrame({"donor_id": donors, "cell_type": cell_types}).groupby(
        ["donor_id", "cell_type"], observed=True
    )
    for (donor, cell_type), positions in groups.indices.items():
        expected = counts[positions].sum(axis=0).astype(np.int64)
        group_size = len(positions)
        if group_size >= MIN_CELLS:
            assert (donor, cell_type) in pb.index, f"{(donor, cell_type)} missing"
            got = pb.loc[(donor, cell_type)].to_numpy(dtype=np.int64)
            assert np.array_equal(got, expected), f"sum mismatch for {(donor, cell_type)}"
            assert group_size >= MIN_CELLS
        else:
            assert (donor, cell_type) not in pb.index

    # toy layout: 6 donors x 3 cell types, each group >= 30 cells -> all kept
    assert len(pb) == 18
    assert set(pb.columns) == set(adata.var_names)


def test_min_cells_filter():
    """A synthetic group with < 20 cells is dropped from the pseudobulk
    index, while a large group survives."""
    adata = _synthetic_adata()
    # shrink D01's B cells (30) down to 5 cells
    is_d01_bcell = (
        (adata.obs["donor_id"].astype(str) == "D01")
        & (adata.obs["cell_type"].astype(str) == "B_cell")
    ).to_numpy()
    drop = np.flatnonzero(is_d01_bcell)[5:]
    all_pos = np.array(sorted(set(range(adata.n_obs)) - set(drop)), dtype=int)
    small = adata[all_pos].copy()

    pb = pseudobulk_counts(small, MIN_CELLS)
    assert ("D01", "B_cell") not in pb.index
    assert ("D01", "T_cell") in pb.index
    assert ("D01", "Monocyte") in pb.index
    # every kept group must genuinely have >= 20 cells
    sizes = (
        pd.DataFrame(
            {
                "donor_id": small.obs["donor_id"].astype(str),
                "cell_type": small.obs["cell_type"].astype(str),
            }
        )
        .groupby(["donor_id", "cell_type"], observed=True)
        .size()
    )
    for (donor, cell_type) in pb.index:
        assert sizes.loc[(donor, cell_type)] >= MIN_CELLS


def test_pseudobulk_dtypes_integer(adata):
    """All pseudobulk values are integral (int64) and no mutation of adata."""
    X_before = _counts_dense(adata).copy()
    pb = pseudobulk_counts(adata, MIN_CELLS)
    assert all(np.issubdtype(dtype, np.integer) for dtype in pb.dtypes)
    assert np.array_equal(pb.to_numpy(), np.floor(pb.to_numpy()))
    # purity: layers['counts'] untouched
    assert np.array_equal(_counts_dense(adata), X_before)
