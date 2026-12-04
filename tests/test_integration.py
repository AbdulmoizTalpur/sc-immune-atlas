"""Tests for sc_atlas.integration (CONTRACT section 9, test_integration.py).

1. test_harmony_shape  - harmony runs and produces X_pca_harmony with the same
                         shape as X_pca, (n_obs, cfg.integration.n_pcs).
2. test_deterministic_under_seed - two fresh toy loads + run_integration with the
                         same seed -> identical X_pca / UMAPs / best embedding,
                         identical leiden labels (annotation.run_leiden, CONTRACT
                         section 9.2). If annotation.py is not present yet at
                         collection time (parallel lane), the leiden assertion is
                         skipped with a logged note and determinism is validated
                         on X_pca + UMAP + benchmark selection only.
3. test_scvi_flag_off  - with run_scvi=False the run completes and never writes
                         X_scVI (the CPU-CI path).

Fixture policy (CONTRACT section 9): the toy config is load_config() with source
"toy". The toy AnnData is loaded via sc_atlas.data_loader.load_data when that
module is present; if the committed data/toy_pbmc.h5ad is not yet on disk (Lane 1
generates it concurrently), an in-memory synthetic AnnData matching the CONTRACT
section 5 shape (600 cells x 500 genes, 6 donors, 3 cell types,
layers['counts'] int32) is built inline - no import of scripts/.
"""

from __future__ import annotations

import dataclasses
import logging
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import pytest

from sc_atlas.config import load_config
from sc_atlas.integration import run_integration

logger = logging.getLogger("sc_atlas.test_integration")

# CONTRACT section 9.2: leiden determinism via annotation.run_leiden (Lane 4).
try:
    from sc_atlas.annotation import run_leiden  # noqa: F401

    HAS_ANNOTATION = True
except ImportError:  # parallel lane not written yet at collection time
    run_leiden = None
    HAS_ANNOTATION = False


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture()
def toy_cfg(tmp_path):
    """Toy config = load_config() with source toy (CONTRACT section 9).

    All pipeline outputs (figures, benchmark CSV, processed artifacts) are
    redirected under tmp_path so the test run never overwrites repo artifacts.
    """
    cfg_path = Path(__file__).resolve().parents[1] / "configs" / "pipeline_config.yaml"
    cfg = load_config(cfg_path)
    assert cfg.data.source == "toy"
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
def adata(toy_cfg):
    return _load_toy_adata(toy_cfg)


@pytest.fixture()
def integrated(toy_cfg):
    a = _load_toy_adata(toy_cfg)
    run_integration(a, toy_cfg)
    return a


# ---------------------------------------------------------------------------
# Toy-data access (data_loader when available; CONTRACT section 5 synthetic inline)
# ---------------------------------------------------------------------------


def _load_toy_adata(cfg) -> ad.AnnData:
    """Prefer data_loader.load_data on the committed toy h5ad; fall back to a
    direct read, and to an inline section 5 synthetic object if the file is absent."""
    path = Path(cfg.data.toy_path)
    if path.exists():
        try:
            from sc_atlas.data_loader import load_data

            return load_data(cfg)
        except ImportError:
            adata = ad.read_h5ad(path)
            if "counts" not in adata.layers:
                adata.layers["counts"] = np.asarray(adata.X).astype(np.int32)
            return adata
    logger.warning(
        "[sc_atlas] toy h5ad (%s) not found; using the inline CONTRACT section 5 "
        "synthetic AnnData",
        path,
    )
    return _synthetic_toy()


def _synthetic_toy(seed: int = 42) -> ad.AnnData:
    """In-memory CONTRACT section 5 stand-in: 600 cells x 500 genes, 6 donors,
    3 cell types, layers['counts'] int32 (tier-1 numpy only, deterministic)."""
    rng = np.random.default_rng(seed)
    n_donors, per_donor, n_genes = 6, 100, 500
    donors = [f"D{i + 1:02d}" for i in range(n_donors)]
    disease_map = {d: ("healthy" if i < 3 else "disease") for i, d in enumerate(donors)}
    sex_map = {d: ("F" if i % 2 == 0 else "M") for i, d in enumerate(donors)}
    age_map = {d: int(a) for d, a in zip(donors, rng.integers(25, 61, size=n_donors))}
    cell_types = ["T_cell", "B_cell", "Monocyte"]
    per_type = {"T_cell": 35, "B_cell": 30, "Monocyte": 35}
    donor_lib = rng.uniform(0.8, 1.3, size=n_donors)  # visible batch shift

    base = np.maximum(rng.lognormal(0.5, 1.0, size=n_genes), 0.05)
    base[11:21] = 0.2  # mt genes: low base expression
    base[21:41] = 2.0  # ribo genes: moderate
    base[41:43] = 0.05  # hb genes: very low
    boost = np.ones((3, n_genes))
    boost[0, 0:5] = 20.0  # CD3D, CD4, CD8A, NKG7, GNLY -> T_cell
    boost[1, 5:7] = 20.0  # MS4A1, CD79A -> B_cell
    boost[2, 7:10] = 20.0  # CD14, FCGR3A, FCER1A -> Monocyte
    boost[2, 10] = 5.0  # PPBP weak Monocyte marker

    rows = []
    lam = np.zeros((n_donors * per_donor, n_genes))
    r = 0
    for di, donor in enumerate(donors):
        for ct in cell_types:
            for j in range(per_type[ct]):
                rows.append(
                    (f"{donor}-{ct}-{j:03d}", donor, disease_map[donor], ct, sex_map[donor], age_map[donor])
                )
                lam[r] = base * boost[cell_types.index(ct)] * donor_lib[di] * rng.lognormal(0.0, 0.3)
                r += 1
    counts = rng.poisson(lam).astype(np.int32)

    var_names = (
        ["CD3D", "CD4", "CD8A", "NKG7", "GNLY", "MS4A1", "CD79A", "CD14", "FCGR3A", "FCER1A", "PPBP"]
        + ["MT-CO1", "MT-CO2", "MT-CO3", "MT-CYB", "MT-ND1", "MT-ND2", "MT-ND3", "MT-ND4", "MT-ATP6", "MT-ATP8"]
        + [f"RPS{i:02d}" for i in range(1, 11)]
        + [f"RPL{i:02d}" for i in range(1, 11)]
        + ["HBA1", "HBB"]
        + [f"GENE{i:04d}" for i in range(1, 458)]
    )
    assert len(var_names) == n_genes

    obs = pd.DataFrame(
        rows, columns=["obs_id", "donor_id", "disease", "cell_type", "sex", "age"]
    ).set_index("obs_id")
    adata = ad.AnnData(X=counts.copy(), obs=obs, var=pd.DataFrame(index=var_names))
    adata.layers["counts"] = counts.copy()  # immutable ground truth (CONTRACT section 2.2)
    for col in ("donor_id", "disease", "cell_type", "sex"):
        adata.obs[col] = pd.Categorical(adata.obs[col].astype(str), categories=sorted(set(adata.obs[col])))
    return adata


# ---------------------------------------------------------------------------
# Tests (CONTRACT section 9, test_integration.py)
# ---------------------------------------------------------------------------


def test_harmony_shape(integrated, toy_cfg):
    pytest.importorskip("harmonypy")
    adata = integrated
    n_obs = adata.n_obs
    n_pcs = toy_cfg.integration.n_pcs
    assert "X_pca_harmony" in adata.obsm
    assert adata.obsm["X_pca_harmony"].shape == adata.obsm["X_pca"].shape == (n_obs, n_pcs)
    assert "X_umap_harmony" in adata.obsm
    assert adata.obsm["X_umap_harmony"].shape == (n_obs, 2)
    assert "harmony_neighbors" in adata.uns


def test_deterministic_under_seed(toy_cfg):
    a1 = _load_toy_adata(toy_cfg)
    a2 = _load_toy_adata(toy_cfg)
    m1 = run_integration(a1, toy_cfg)
    m2 = run_integration(a2, toy_cfg)

    # embeddings are reproducible under the same random_seed
    assert np.allclose(a1.obsm["X_pca"], a2.obsm["X_pca"])
    assert np.allclose(a1.obsm["X_umap_unintegrated"], a2.obsm["X_umap_unintegrated"])
    if "X_pca_harmony" in a1.obsm:
        assert np.allclose(a1.obsm["X_pca_harmony"], a2.obsm["X_pca_harmony"])
        assert np.allclose(a1.obsm["X_umap_harmony"], a2.obsm["X_umap_harmony"])

    # benchmark selection is the same
    assert a1.uns["best_embedding"] == a2.uns["best_embedding"]
    assert a1.uns["best_neighbors_key"] == a2.uns["best_neighbors_key"]
    if m1 is not None and m2 is not None:
        pd.testing.assert_frame_equal(m1, m2, check_exact=False)

    # leiden labels identical (CONTRACT section 9.2; annotation owned by Lane 4)
    if HAS_ANNOTATION:
        run_leiden(a1, toy_cfg)
        run_leiden(a2, toy_cfg)
        l1 = a1.obs["leiden"].astype(str).to_numpy()
        l2 = a2.obs["leiden"].astype(str).to_numpy()
        assert (l1 == l2).all()
    else:
        logger.warning(
            "[sc_atlas] sc_atlas.annotation not available yet; leiden determinism "
            "not checked (validated on X_pca + UMAP + benchmark selection only)"
        )


def test_scvi_flag_off(toy_cfg):
    # force the CPU-CI path regardless of the yaml contents
    cfg_off = dataclasses.replace(
        toy_cfg,
        integration=dataclasses.replace(toy_cfg.integration, run_scvi=False),
    )
    adata = _load_toy_adata(cfg_off)
    metrics = run_integration(adata, cfg_off)

    assert "X_scVI" not in adata.obsm
    assert "X_umap_scvi" not in adata.obsm
    assert "scvi_neighbors" not in adata.uns
    assert adata.uns["best_embedding"] in {"X_pca", "X_pca_harmony", "X_scVI"}
    assert adata.uns["best_neighbors_key"] == {
        "X_pca": "neighbors",
        "X_pca_harmony": "harmony_neighbors",
        "X_scVI": "scvi_neighbors",
    }[adata.uns["best_embedding"]]

    # CONTRACT section 2.2: counts are untouched; X holds log1p-normalized values
    assert np.issubdtype(adata.layers["counts"].dtype, np.integer)
    assert "log1p_norm" in adata.layers
    assert adata.layers["log1p_norm"].dtype == np.float32
    assert "highly_variable" in adata.var

    # benchmark may be a df (scib or sklearn fallback) or None (run_benchmark false)
    if cfg_off.integration.run_benchmark:
        assert metrics is not None and len(metrics) > 0
    else:
        assert metrics is None
