"""Configuration schema and loader for the sc-immune-atlas pipeline.

This module is the single source of truth for pipeline configuration. All other
modules import `load_config` / `optional_import` from here (see CONTRACT.md §3.2).

Behavior of `load_config`:
- Reads the YAML with `yaml.safe_load`.
- Constructs nested frozen dataclasses field-by-field.
- Unknown keys raise `ValueError` ("[sc_atlas] unknown config key: <key>").
- Wrong types raise `ValueError` (message prefixed "[sc_atlas]").
- Missing keys fall back to the dataclass defaults declared below.
"""

from __future__ import annotations

import importlib
import logging
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Optional, Union, get_args, get_origin, get_type_hints

import yaml

logger = logging.getLogger("sc_atlas.config")


# --------------------------------------------------------------------------- #
# Frozen dataclass schema (exact fields per CONTRACT.md §3.2)
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class DataConfig:
    source: str = "toy"
    toy_path: str = "data/toy_pbmc.h5ad"
    raw_path: str = "data/raw/pbmc.h5ad"
    backed: bool = True
    donors: Optional[list[str]] = None
    n_donors: Optional[int] = None
    n_cells_per_donor: Optional[int] = 2500


@dataclass(frozen=True)
class QCConfig:
    min_cells_per_gene: int = 10
    nmads_log: float = 5.0
    nmads_mt: float = 3.0
    mt_hard_cap: float = 0.15
    run_scrublet: bool = True
    scrublet_expected_rate: Optional[float] = None


@dataclass(frozen=True)
class IntegrationConfig:
    n_hvgs: int = 3000
    n_pcs: int = 30
    n_neighbors: int = 15
    target_sum: float = 1e4
    run_scvi: bool = False
    scvi_max_epochs: int = 100
    scvi_n_latent: int = 30
    run_benchmark: bool = True


@dataclass(frozen=True)
class AnnotationConfig:
    resolutions: list[float] = field(default_factory=lambda: [0.4, 0.8, 1.2])
    markers: list[str] = field(default_factory=lambda: [
        "CD3D", "CD4", "CD8A", "NKG7", "GNLY", "MS4A1", "CD79A",
        "CD14", "FCGR3A", "FCER1A", "PPBP",
    ])
    run_celltypist: bool = False
    celltypist_model: str = "Immune_All_Low.pkl"


@dataclass(frozen=True)
class DEConfig:
    target_cell_type: str = "Monocyte"
    group_case: str = "disease"
    group_control: str = "healthy"
    min_cells_per_donor: int = 20
    covariates: list[str] = field(default_factory=lambda: ["sex", "age"])
    fdr_max: float = 0.05
    lfc_threshold: float = 1.0


@dataclass(frozen=True)
class EnrichmentConfig:
    run_enrichment: bool = True
    libraries: list[str] = field(
        default_factory=lambda: ["MSigDB_Hallmark_2020", "Reactome_2022"]
    )
    up_only: bool = True


@dataclass(frozen=True)
class PathsConfig:
    figures_dir: str = "figures"
    processed_dir: str = "data/processed"
    processed_file: str = "atlas_processed.h5ad"


@dataclass(frozen=True)
class PipelineConfig:
    random_seed: int = 42
    data: DataConfig = field(default_factory=DataConfig)
    qc: QCConfig = field(default_factory=QCConfig)
    integration: IntegrationConfig = field(default_factory=IntegrationConfig)
    annotation: AnnotationConfig = field(default_factory=AnnotationConfig)
    de: DEConfig = field(default_factory=DEConfig)
    enrichment: EnrichmentConfig = field(default_factory=EnrichmentConfig)
    paths: PathsConfig = field(default_factory=PathsConfig)


_SECTION_TYPES = {
    "data": DataConfig,
    "qc": QCConfig,
    "integration": IntegrationConfig,
    "annotation": AnnotationConfig,
    "de": DEConfig,
    "enrichment": EnrichmentConfig,
    "paths": PathsConfig,
}

_TOP_LEVEL_KEYS = {"random_seed"} | set(_SECTION_TYPES)


def _is_optional(annotation) -> bool:
    origin = get_origin(annotation)
    if origin is Union:
        args = get_args(annotation)
        return type(None) in args and len(args) == 2
    return False


def _check_type(name: str, value, annotation) -> None:
    """Validate `value` against a (possibly Optional/list) annotation."""
    if _is_optional(annotation):
        if value is None:
            return
        annotation = next(a for a in get_args(annotation) if a is not type(None))

    origin = get_origin(annotation)

    if origin is list:
        if not isinstance(value, list):
            raise ValueError(
                f"[sc_atlas] config key '{name}' must be a list, got "
                f"{type(value).__name__}"
            )
        return

    if annotation is float:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(
                f"[sc_atlas] config key '{name}' must be a number, got "
                f"{type(value).__name__}"
            )
        return

    if annotation is int:
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError(
                f"[sc_atlas] config key '{name}' must be an integer, got "
                f"{type(value).__name__}"
            )
        return

    if annotation is bool:
        if not isinstance(value, bool):
            raise ValueError(
                f"[sc_atlas] config key '{name}' must be a boolean, got "
                f"{type(value).__name__}"
            )
        return

    if annotation is str:
        if not isinstance(value, str):
            raise ValueError(
                f"[sc_atlas] config key '{name}' must be a string, got "
                f"{type(value).__name__}"
            )
        return


def _build_section(cls, raw: dict, prefix: str):
    """Construct a frozen dataclass from a raw dict, honoring defaults."""
    hints = get_type_hints(cls)
    known = {f.name for f in fields(cls)}
    for key in raw:
        if key not in known:
            raise ValueError(f"[sc_atlas] unknown config key: {prefix}{key}")
    kwargs = {}
    for f in fields(cls):
        if f.name in raw:
            value = raw[f.name]
            _check_type(f"{prefix}{f.name}", value, hints[f.name])
        else:
            value = f.default if f.default is not dataclass.MISSING else f.default_factory()
        kwargs[f.name] = value
    return cls(**kwargs)


def load_config(path: str | Path = "configs/pipeline_config.yaml") -> PipelineConfig:
    """Load and validate a pipeline YAML config into a frozen PipelineConfig."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"[sc_atlas] config file not found: {path}")
    with open(path, "r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    if raw is None:
        raw = {}
    if not isinstance(raw, dict):
        raise ValueError("[sc_atlas] config root must be a mapping")

    for key in raw:
        if key not in _TOP_LEVEL_KEYS:
            raise ValueError(f"[sc_atlas] unknown config key: {key}")

    top_kwargs: dict = {}
    if "random_seed" in raw:
        _check_type("random_seed", raw["random_seed"], int)
        top_kwargs["random_seed"] = raw["random_seed"]

    for section, cls in _SECTION_TYPES.items():
        section_raw = raw.get(section)
        if section_raw is None:
            top_kwargs[section] = cls()
            continue
        if not isinstance(section_raw, dict):
            raise ValueError(
                f"[sc_atlas] config section '{section}' must be a mapping"
            )
        top_kwargs[section] = _build_section(cls, section_raw, f"{section}.")

    return PipelineConfig(**top_kwargs)


def optional_import(module_name: str):
    """Import a module, returning None (with a warning) if unavailable.

    This is the ONLY sanctioned guard helper for tier-2/3 optional dependencies.
    An ImportError must never escape an optional pipeline stage.
    """
    try:
        return importlib.import_module(module_name)
    except ImportError as exc:
        logger.warning(
            "[sc_atlas] optional dependency '%s' unavailable: %s", module_name, exc
        )
        return None
