"""Flags for labels that may rest on evidence the model itself uses.

A ClinVar classification that cites the Kircher MPRA, or whose submitters mention reporter assays
(PS3/BS3) or computational predictors and conservation (PP3/BP4), would let the model partly
"predict" its own label. Flagged variants stay in the data; evaluation re-runs without them.
The text check is necessarily partial: many submissions give no explanation. Template sentences
that list the criteria a lab may use ("based on a combination of the following: ...") are ignored
for the functional-assay words: they do not say that an assay was done.
"""

from __future__ import annotations

import polars as pl

from regvar.config import CircularityConfig


def circularity_flags(
    clinvar_ids: pl.Series,
    citations: pl.DataFrame,
    submissions: pl.DataFrame,
    config: CircularityConfig,
) -> pl.DataFrame:
    """Columns: clinvar_id, cites_mpra, functional_evidence_text, computational_evidence_text.

    ``citations`` has clinvar_id, pmid; ``submissions`` has clinvar_id, text (one row per
    submission, free text from the submitter).
    """
    ids = pl.DataFrame({"clinvar_id": clinvar_ids.unique()})
    cites = (
        citations.filter(pl.col("pmid").is_in(list(config.mpra_pmids)))
        .select("clinvar_id")
        .unique()
        .with_columns(cites_mpra=pl.lit(True))
    )
    text = submissions.group_by("clinvar_id").agg(
        functional_evidence_text=pl.col("text")
        .str.replace_all(config.criteria_menu, "")
        .str.contains(config.functional_terms)
        .any(),
        computational_evidence_text=pl.col("text").str.contains(config.computational_terms).any(),
    )
    return (
        ids.join(cites, on="clinvar_id", how="left")
        .join(text, on="clinvar_id", how="left")
        .with_columns(
            pl.col(
                "cites_mpra", "functional_evidence_text", "computational_evidence_text"
            ).fill_null(False)
        )
    )
