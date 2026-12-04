"""sc-immune-atlas CLI (CONTRACT.md §4.7 + §6).

`sc-atlas run --config <yaml>` executes the full pipeline in the exact
§6 call order and writes the processed h5ad. Any unhandled error
propagates so CI fails loudly.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Annotated

# matplotlib backend must be set BEFORE any plotting module import (§2.3)
import matplotlib

matplotlib.use("Agg")

import typer  # noqa: E402

from sc_atlas import data_loader, differential_expr, enrichment, integration, annotation, qc  # noqa: E402
from sc_atlas.config import load_config  # noqa: E402

app = typer.Typer(
    help="sc-immune-atlas: multi-donor scRNA-seq integration & pseudobulk DE pipeline"
)


@app.callback()
def _main() -> None:
    """sc-immune-atlas: multi-donor scRNA-seq integration & pseudobulk DE pipeline.

    Without a callback, typer collapses a single-command app into the command
    itself, which breaks the `sc-atlas run --config <path>` subcommand form.
    """


@app.command()
def run(
    config: Annotated[
        Path,
        typer.Option(
            "--config",
            "-c",
            help="Path to pipeline_config.yaml",
        ),
    ] = Path("configs/pipeline_config.yaml"),
) -> None:
    """Full pipeline; see CONTRACT.md §6 for the exact call order."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    logger = logging.getLogger("sc_atlas.cli")

    logger.info("=== Stage 0: load_config ===")
    cfg = load_config(config)

    logger.info("=== Stage 1: data_loader.load_data ===")
    adata = data_loader.load_data(cfg)

    logger.info("=== Stage 2: qc.run_qc ===")
    adata = qc.run_qc(adata, cfg)

    logger.info("=== Stage 3: integration.run_integration ===")
    integration.run_integration(adata, cfg)

    logger.info("=== Stage 4: annotation.annotate ===")
    annotation.annotate(adata, cfg)

    logger.info("=== Stage 5: differential_expr.run_de ===")
    results = differential_expr.run_de(adata, cfg)

    logger.info("=== Stage 6: enrichment.run_enrichment ===")
    enrichment.run_enrichment(results["pseudobulk"], cfg)

    logger.info("=== Stage 7: write processed h5ad ===")
    out_dir = Path(cfg.paths.processed_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / cfg.paths.processed_file
    adata.write_h5ad(out_path)
    logger.info("[sc_atlas] wrote %s", out_path)


if __name__ == "__main__":
    app()
