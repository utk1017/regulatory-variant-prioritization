"""The variant table later layers read: identity, labels, strata, conservation, gene context."""

from __future__ import annotations

import polars as pl

from regvar.schema import Status

KEYS = ["variant_key", "gene_id"]
VARIANT_COLUMNS = (
    "variant_key",
    "gene_id",
    "chrom",
    "pos",
    "ref",
    "alt",
    "region_class",
    "tss_distance",
    "label",
    "clinvar_id",
    "is_labelled",
    "is_population",
    "is_vus",
    "is_saturation",
    "element",
    "ccre_class",
    "cites_mpra",
    "functional_evidence_text",
    "computational_evidence_text",
)
GENE_COLUMNS = (
    "gene_id",
    "gene_symbol",
    "disease_id",
    "disease_label",
    "mechanism",
    "inheritance",
    "scope",
    "phaplo",
    "ptriplo",
    "hi_score",
    "ts_score",
    "loeuf",
)


def variant_table(
    variants: pl.DataFrame,
    strata: pl.DataFrame,
    gene_context: pl.DataFrame,
    evidence: pl.DataFrame,
) -> pl.DataFrame:
    """One row per variant and gene with everything stage 2, calibration and output need.

    Conservation (phyloP) is a variant-level feature here, not a stage-1 channel: it measures
    constraint, not a regulatory mechanism.
    """
    phylop = evidence.filter(
        (pl.col("modality") == "conservation")
        & (pl.col("status") == Status.OBSERVED_POSITIVE.value)
    ).select(*KEYS, phylop="effect")
    genes = gene_context.select(GENE_COLUMNS).unique("gene_id", keep="first")
    return (
        variants.select(VARIANT_COLUMNS)
        .join(strata.select(*KEYS, "stratum", "in_scope", "lab_modalities"), on=KEYS, how="left")
        .join(phylop.unique(KEYS), on=KEYS, how="left")
        .join(genes, on="gene_id", how="left")
    )
