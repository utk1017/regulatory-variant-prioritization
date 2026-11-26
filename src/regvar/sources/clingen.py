"""ClinGen gene-disease validity and dosage sensitivity curations."""

from __future__ import annotations

from pathlib import Path

import polars as pl

VALIDITY_ORDER = (
    "Definitive",
    "Strong",
    "Moderate",
    "Limited",
    "Disputed",
    "Refuted",
    "No Known Disease Relationship",
)


def parse_validity(path: Path) -> pl.DataFrame:
    """Columns: gene_symbol, hgnc_id, disease_label, disease_id (MONDO), moi, classification."""
    raw = pl.read_csv(path, skip_rows=4, infer_schema_length=0)
    return (
        raw.filter(~pl.col("GENE SYMBOL").str.starts_with("+"))
        .select(
            gene_symbol=pl.col("GENE SYMBOL"),
            hgnc_id=pl.col("GENE ID (HGNC)"),
            disease_label=pl.col("DISEASE LABEL"),
            disease_id=pl.col("DISEASE ID (MONDO)"),
            moi=pl.col("MOI"),
            classification=pl.col("CLASSIFICATION"),
        )
        .unique()
    )


def parse_dosage(path: Path) -> pl.DataFrame:
    """Columns: gene_symbol, entrez_id, hi_score, ts_score.

    Scores: 3 sufficient, 2 some, 1 little evidence, 0 none, 30 autosomal recessive, 40 dosage
    sensitivity unlikely; null when not yet evaluated.
    """
    lines = path.read_text(encoding="utf-8").splitlines()
    header_at = next(i for i, line in enumerate(lines) if line.startswith("#Gene Symbol"))
    raw = pl.read_csv(path, separator="\t", skip_rows=header_at, infer_schema_length=0)
    return raw.select(
        gene_symbol=pl.col("#Gene Symbol"),
        entrez_id=pl.col("Gene ID"),
        hi_score=pl.col("Haploinsufficiency Score").cast(pl.Int64, strict=False),
        ts_score=pl.col("Triplosensitivity Score").cast(pl.Int64, strict=False),
    )
