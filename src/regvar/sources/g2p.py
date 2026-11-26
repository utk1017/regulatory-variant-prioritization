"""Gene2Phenotype (all panels): mechanism and allelic requirement per gene-disease record."""

from __future__ import annotations

from pathlib import Path

import polars as pl

COLUMNS = {
    "gene symbol": "gene_symbol",
    "hgnc id": "hgnc_id",
    "disease name": "disease_name",
    "disease MONDO": "disease_mondo",
    "disease mim": "disease_mim",
    "allelic requirement": "allelic_requirement",
    "confidence": "confidence",
    "molecular mechanism": "molecular_mechanism",
    "variant types": "variant_types",
    "variant consequence": "variant_consequence",
}


def parse(path: Path) -> pl.DataFrame:
    raw = pl.read_csv(path, infer_schema_length=0)
    missing = set(COLUMNS) - set(raw.columns)
    if missing:
        raise ValueError(f"G2P release lacks expected columns: {sorted(missing)}")
    return raw.select(pl.col(old).alias(new) for old, new in COLUMNS.items()).with_columns(
        hgnc_id=pl.when(pl.col("hgnc_id").str.starts_with("HGNC:"))
        .then(pl.col("hgnc_id"))
        .otherwise(pl.concat_str(pl.lit("HGNC:"), pl.col("hgnc_id")))
    )
