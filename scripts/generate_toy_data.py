"""Generate the committed toy PBMC dataset for sc-immune-atlas.

Spec (CONTRACT.md §5): 600 cells x 500 genes, negative-binomial counts,
per-donor batch shifts (library size + disjoint gene blocks), MT spikes,
30 true DE genes (GENE0001..GENE0030) upregulated in Monocytes of disease
donors, and real marker gene names.

Tier-1 dependencies only (numpy / pandas / anndata). Deterministic given
the seed (default 42) — `main()` regenerates the committed
`data/toy_pbmc.h5ad` byte-for-byte equivalent in content.

Usage:
    python scripts/generate_toy_data.py [--out data/toy_pbmc.h5ad] [--seed 42]
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd

logger = logging.getLogger("sc_atlas.generate_toy_data")

# ---------------------------------------------------------------- gene panel

MARKER_GENES = {
    "T_cell": ["CD3D", "CD4", "CD8A", "NKG7", "GNLY"],
    "B_cell": ["MS4A1", "CD79A"],
    "Monocyte": ["CD14", "FCGR3A", "FCER1A", "PPBP"],  # PPBP = weak, 5x boost
}
MT_GENES = [
    "MT-CO1", "MT-CO2", "MT-CO3", "MT-CYB", "MT-ND1",
    "MT-ND2", "MT-ND3", "MT-ND4", "MT-ATP6", "MT-ATP8",
]
RIBO_GENES = [f"RPS{i:02d}" for i in range(1, 11)] + \
             [f"RPL{i:02d}" for i in range(1, 11)]
HB_GENES = ["HBA1", "HBB"]

N_TRUE_DE = 30          # GENE0001..GENE0030
N_DE = N_TRUE_DE

CELL_TYPES = [("T_cell", 35), ("B_cell", 30), ("Monocyte", 35)]


def _build_var(n_genes: int) -> pd.DataFrame:
    """Exact gene panel per CONTRACT.md §5; returns a var DataFrame."""
    if n_genes < 73:  # fixed panel is 73 genes; need at least that plus blocks
        raise ValueError(
            f"[sc_atlas] n_genes must be >= 73 to hold the fixed panel, got {n_genes}"
        )
    names: list[str] = []
    gene_class: list[str] = []
    marker_of: list[str] = []
    for ct in ("T_cell", "B_cell", "Monocyte"):
        for g in MARKER_GENES[ct]:
            names.append(g)
            gene_class.append("marker")
            marker_of.append(ct)
    names.extend(MT_GENES)
    gene_class.extend(["mt"] * len(MT_GENES))
    marker_of.extend([""] * len(MT_GENES))
    names.extend(RIBO_GENES)
    gene_class.extend(["ribo"] * len(RIBO_GENES))
    marker_of.extend([""] * len(RIBO_GENES))
    names.extend(HB_GENES)
    gene_class.extend(["hb"] * len(HB_GENES))
    marker_of.extend([""] * len(HB_GENES))
    n_background = n_genes - len(names)
    if n_background < N_TRUE_DE:
        raise ValueError(
            f"[sc_atlas] n_genes={n_genes} leaves no room for "
            f"{N_TRUE_DE} DE + background genes"
        )
    background = [f"GENE{i:04d}" for i in range(1, n_background + 1)]
    names.extend(background)
    # GENE0001..GENE0030 are the true DE genes (class 'de'); rest background.
    de_names = set(background[:N_TRUE_DE])
    gene_class.extend(
        "de" if g in de_names else "background" for g in background
    )
    marker_of.extend([""] * n_background)
    is_true_de = [g in de_names for g in names]

    var = pd.DataFrame(
        {
            "gene_class": pd.Categorical(gene_class),
            "marker_of": marker_of,
            "is_true_de": is_true_de,
        },
        index=pd.Index(names, name=None),
    )
    return var


def generate_toy_data(seed: int = 42, n_donors: int = 6,
                       n_cells_per_donor: int = 100,
                       n_genes: int = 500) -> ad.AnnData:
    """Generate the toy PBMC AnnData (CONTRACT.md §5, deterministic in `seed`)."""
    rng = np.random.default_rng(seed)

    # ------------------------------------------------------------ obs design
    donor_ids = [f"D{i:02d}" for i in range(1, n_donors + 1)]
    # D01-D03 healthy, D04-D06 disease (last donors carry 'disease');
    # with the default 6 donors this yields exactly 3 + 3.
    # D01-D03 healthy, D04-D06 disease: last n_donors//2 donors are 'disease'.
    n_disease = n_donors // 2
    diseases = (["healthy"] * (n_donors - n_disease)) + (["disease"] * n_disease)
    # donor-level covariates
    sexes = ["F" if i % 2 == 0 else "M" for i in range(n_donors)]  # alternating
    ages = rng.integers(25, 61, size=n_donors)                     # 25..60 incl.

    obs_rows = []
    for d_idx, donor in enumerate(donor_ids):
        counts_left = n_cells_per_donor
        for ct, n_ct in CELL_TYPES:
            n_ct = min(n_ct, counts_left) if d_idx == n_donors - 1 else n_ct
            counts_left -= n_ct
            for j in range(n_ct):
                obs_rows.append(
                    {
                        "donor_id": donor,
                        "disease": diseases[d_idx],
                        "cell_type": ct,
                        "sex": sexes[d_idx],
                        "age": int(ages[d_idx]),
                        "_j": j,
                    }
                )
    obs = pd.DataFrame(obs_rows)
    obs.index = [
        f"{row['donor_id']}-{row['cell_type']}-{row['_j']:03d}"
        for _, row in obs.iterrows()
    ]
    obs = obs.drop(columns=["_j"])
    n_cells = len(obs)
    total_cells = n_donors * n_cells_per_donor
    if n_cells != total_cells:
        raise ValueError(
            f"[sc_atlas] cell layout produced {n_cells} cells, expected "
            f"{total_cells}"
        )

    # ------------------------------------------------------------ var / genes
    var = _build_var(n_genes)
    gene_names = list(var.index)
    n_genes_actual = len(gene_names)

    # ------------------------------------------------------------ means
    # 1. Per-gene base mean: LogNormal(0.5, 1.0), floored at 0.05.
    base_mean = rng.lognormal(mean=0.5, sigma=1.0, size=n_genes_actual)
    base_mean = np.maximum(base_mean, 0.05)

    # Low base expression for MT genes, moderate for ribo, very low for hb.
    class_idx = {
        c: np.asarray(var["gene_class"] == c).nonzero()[0] for c in
        ("mt", "ribo", "hb")
    }
    base_mean[class_idx["mt"]] = np.minimum(base_mean[class_idx["mt"]], 0.2)
    base_mean[class_idx["ribo"]] = np.maximum(base_mean[class_idx["ribo"]], 1.0)
    base_mean[class_idx["hb"]] = np.minimum(base_mean[class_idx["hb"]], 0.1)

    # Cell-type profile: (n_cells, n_genes) mean matrix.
    cell_type_arr = obs["cell_type"].to_numpy()
    mu = np.tile(base_mean, (n_cells, 1)).astype(np.float64)

    # 2. Marker boost: x20 in marker_of cell type (PPBP x5).
    marker_mask = np.asarray(var["gene_class"] == "marker")
    for ct in MARKER_GENES:
        in_ct = cell_type_arr == ct
        for gene in MARKER_GENES[ct]:
            g = gene_names.index(gene)
            boost = 5.0 if gene == "PPBP" else 20.0
            mu[in_ct, g] *= boost

    # 3a. DE: fold-change Uniform(1.5, 4.0) per gene on the mean, applied to
    # Monocytes of disease donors.
    de_fc = rng.uniform(1.5, 4.0, size=N_TRUE_DE)
    de_idx = np.flatnonzero(np.asarray(var["is_true_de"]))
    de_cells = (cell_type_arr == "Monocyte") & \
               (obs["disease"].to_numpy() == "disease")
    for k, g in enumerate(de_idx):
        mu[de_cells, g] *= de_fc[k]

    # 3b. Batch shift: per-donor library-size multiplier Uniform(0.8, 1.3)...
    lib_mult = rng.uniform(0.8, 1.3, size=n_donors)
    donor_arr = obs["donor_id"].to_numpy()
    for d_idx, donor in enumerate(donor_ids):
        mu[donor_arr == donor, :] *= lib_mult[d_idx]

    # 3c. ...plus per-donor disjoint gene blocks: donor i (0-based) shifts
    # background genes GENE0031+40i .. GENE0030+40(i+1) by x1.6 (blocks stay
    # out of GENE0001..GENE0030 so DE truth is unconfounded).
    fixed_panel_len = (sum(len(v) for v in MARKER_GENES.values())
                       + len(MT_GENES) + len(RIBO_GENES) + len(HB_GENES))
    for d_idx in range(n_donors):
        lo_gene = N_DE + 1 + 40 * d_idx       # 1-based GENE index start
        hi_gene = N_DE + 40 * (d_idx + 1)     # 1-based GENE index end (inclusive)
        lo_pos = fixed_panel_len + lo_gene - 1  # full-array 0-based position
        hi_pos = fixed_panel_len + hi_gene - 1
        if hi_pos >= n_genes_actual:
            break  # gene blocks exhausted by panel size
        rows = np.flatnonzero(donor_arr == donor_ids[d_idx])
        cols = np.arange(lo_pos, hi_pos + 1)
        mu[rows[:, None], cols[None, :]] *= 1.6

    # 4. Per-cell library factor: LogNormal(0, 0.3).
    cell_lib = rng.lognormal(mean=0.0, sigma=0.3, size=n_cells)
    mu *= cell_lib[:, None]

    # 5. High-MT spike: 2 cells per donor; MT-gene means x8.
    spike_mask = np.zeros(n_cells, dtype=bool)
    for donor in donor_ids:
        donor_pos = np.flatnonzero(donor_arr == donor)
        picked = rng.choice(donor_pos, size=min(2, len(donor_pos)),
                            replace=False)
        spike_mask[picked] = True
        mu[picked[:, None], class_idx["mt"][None, :]] *= 8.0

    # 6. Negative binomial sampling: var = mu + mu^2/theta, per-gene
    # theta ~ Uniform(0.3, 1.0); gamma-Poisson mixture.
    theta = rng.uniform(0.3, 1.0, size=n_genes_actual)
    # Gamma(shape=theta, scale=mu/theta) -> mean mu, var mu + mu^2/theta.
    lam = rng.gamma(shape=np.tile(theta, (n_cells, 1)), scale=mu / theta)
    counts = rng.poisson(lam).astype(np.int32)

    # ------------------------------------------------------------ AnnData
    obs["donor_id"] = obs["donor_id"].astype(str)
    obs["disease"] = obs["disease"].astype(str)
    obs["cell_type"] = obs["cell_type"].astype(str)
    obs["sex"] = obs["sex"].astype(str)
    obs["age"] = obs["age"].astype("int64")

    adata = ad.AnnData(
        X=counts.astype(np.int32),
        obs=obs,
        var=var,
    )
    adata.layers["counts"] = adata.X.copy()  # immutable ground truth (§2.2)
    adata.uns["toy_params"] = {
        "seed": seed,
        "n_donors": n_donors,
        "n_cells_per_donor": n_cells_per_donor,
        "n_de_genes": N_TRUE_DE,
    }
    return adata


def main(out_path: str = "data/toy_pbmc.h5ad", seed: int = 42) -> None:
    """Regenerate the committed toy h5ad (default seed 42)."""
    parser = argparse.ArgumentParser(
        description="Generate the toy PBMC dataset (600 cells x 500 genes)."
    )
    parser.add_argument("--out", default=out_path,
                        help="Output h5ad path (default: %(default)s)")
    parser.add_argument("--seed", type=int, default=seed,
                        help="Random seed (default: %(default)s)")
    args = parser.parse_args()

    adata = generate_toy_data(seed=args.seed)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    adata.write_h5ad(out, compression="gzip")
    size_mb = out.stat().st_size / (1024 * 1024)
    logger.info(
        "wrote %s: %d cells x %d genes (%.2f MB)",
        out, adata.n_obs, adata.n_vars, size_mb,
    )
    if size_mb >= 5.0:
        raise ValueError(
            f"[sc_atlas] toy dataset {out} is {size_mb:.2f} MB, must be < 5 MB"
        )
    print(f"wrote {out}: {adata.n_obs} cells x {adata.n_vars} genes "
          f"({size_mb:.2f} MB)")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()
