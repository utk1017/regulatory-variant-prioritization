"""GTEx v10 median gene expression per tissue, with UBERON terms for each tissue."""

from __future__ import annotations

import json
from collections.abc import Collection
from pathlib import Path

import polars as pl


def parse_tissues(path: Path) -> pl.DataFrame:
    """Columns: tissue_id, tissue_label, uberon."""
    records = json.loads(path.read_text(encoding="utf-8"))["data"]
    return pl.DataFrame(
        {
            "tissue_id": [r["tissueSiteDetailId"] for r in records],
            "tissue_label": [r["tissueSiteDetail"] for r in records],
            "uberon": [r["ontologyId"] for r in records],
        }
    )


def parse_median_tpm(path: Path, gene_ids: Collection[str] | None = None) -> pl.DataFrame:
    """Long table: gene_id (unversioned), tissue_id, tpm. Optionally restricted to genes."""
    wide = pl.read_csv(path, separator="\t", skip_rows=2).with_columns(
        gene_id=pl.col("Name").str.replace(r"\.\d+$", "")
    )
    if gene_ids is not None:
        wide = wide.filter(pl.col("gene_id").is_in(list(gene_ids)))
    return wide.drop("Name", "Description").unpivot(
        index="gene_id", variable_name="tissue_id", value_name="tpm"
    )
