"""Gene-level dosage sensitivity and constraint: Collins 2022 pHaplo/pTriplo, gnomAD LOEUF."""

from __future__ import annotations

from pathlib import Path

import polars as pl


def parse_collins(path: Path) -> pl.DataFrame:
    """Columns: gene_symbol, phaplo, ptriplo (probabilities of haplo- / triplosensitivity)."""
    raw = pl.read_csv(path, separator="\t")
    return raw.select(
        gene_symbol=pl.col("#gene"),
        phaplo=pl.col("pHaplo").cast(pl.Float64),
        ptriplo=pl.col("pTriplo").cast(pl.Float64),
    )


def parse_gnomad_constraint(path: Path) -> pl.DataFrame:
    """LOEUF on the MANE Select transcript. Columns: gene_id, gene_symbol, loeuf."""
    raw = pl.read_csv(path, separator="\t", infer_schema_length=0)
    return (
        raw.filter(pl.col("mane_select").str.to_lowercase() == "true")
        .filter(pl.col("gene_id").str.starts_with("ENSG"))
        .select(
            gene_id=pl.col("gene_id"),
            gene_symbol=pl.col("gene"),
            loeuf=pl.col("lof.oe_ci.upper").cast(pl.Float64, strict=False),
        )
        .unique("gene_id")
    )
