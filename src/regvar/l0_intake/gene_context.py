"""Gene-level context for stage 2: mechanism, inheritance, dosage sensitivity, constraint."""

from __future__ import annotations

import polars as pl


def build_gene_context(
    panel: pl.DataFrame,
    collins: pl.DataFrame,
    clingen_dosage: pl.DataFrame,
    constraint: pl.DataFrame,
) -> pl.DataFrame:
    """One row per panel gene-disease pair.

    Columns: gene_id, gene_symbol, disease_id, disease_label, mechanism, inheritance, scope,
    kircher_element, phaplo, ptriplo, hi_score, ts_score, loeuf. Missing scores stay null:
    absence of a curation is not evidence of dosage tolerance.
    """
    return (
        panel.select(
            "gene_id",
            "gene_symbol",
            "disease_id",
            "disease_label",
            "mechanism",
            "inheritance",
            "scope",
            pl.col("kircher_element").replace("", None),
        )
        .join(collins, on="gene_symbol", how="left")
        .join(
            clingen_dosage.select("gene_symbol", "hi_score", "ts_score"),
            on="gene_symbol",
            how="left",
        )
        .join(constraint.select("gene_id", "loeuf"), on="gene_id", how="left")
    )
