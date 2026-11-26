"""Stage-1 training variants: Griesemer 3'UTR MPRA variants outside the panel (decided 2026-11-23).

They are unlabelled and never scored. With their lab results and AlphaGenome predictions in the
same cell lines they teach stage 1 how mRNA-level measurements and predictions relate.
"""

from __future__ import annotations

import polars as pl

from regvar.l1_evidence import adapters
from regvar.schema import RegionClass, Status

PRESENT = [Status.OBSERVED_POSITIVE.value, Status.TESTED_NULL.value]


def locate_utr3(
    effects: pl.DataFrame, transcripts: pl.DataFrame, features: pl.DataFrame
) -> pl.DataFrame:
    """Variants inside a MANE Select 3'UTR, with the gene, region class and signed TSS distance.

    Columns: variant_key, gene_id, chrom, pos, ref, alt, region_class, tss_distance. An as-of join
    finds the last 3'UTR segment starting at or before each position (where segments overlap,
    the one starting later wins).
    """
    snvs = (
        effects.select("variant_key", "chrom", "pos", "ref", "alt")
        .unique("variant_key")
        .sort("chrom", "pos")
    )
    utr = (
        features.filter(pl.col("feature") == "three_prime_UTR")
        .join(transcripts.select("gene_id", "chrom", "strand", "tss"), on="gene_id")
        .select("gene_id", "chrom", "strand", "tss", utr_start="start", utr_end="end")
        .sort("chrom", "utr_start")
    )
    hits = snvs.join_asof(
        utr,
        left_on="pos",
        right_on="utr_start",
        by="chrom",
        strategy="backward",
        check_sortedness=False,  # both sides are sorted by chrom, then position, above
    ).filter(pl.col("utr_end").is_not_null() & (pl.col("pos") <= pl.col("utr_end")))
    return hits.select(
        "variant_key",
        "gene_id",
        "chrom",
        "pos",
        "ref",
        "alt",
        region_class=pl.lit(RegionClass.UTR3.value),
        tss_distance=pl.when(pl.col("strand") == "-")
        .then(pl.col("tss") - pl.col("pos"))
        .otherwise(pl.col("pos") - pl.col("tss")),
    )


def training_set(
    effects: pl.DataFrame,
    transcripts: pl.DataFrame,
    features: pl.DataFrame,
    panel_variants: pl.DataFrame,
    context_map: pl.DataFrame,
    *,
    fdr: float,
    version: str,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """(training variants, their present 3'UTR MPRA records), excluding panel variants."""
    located = locate_utr3(effects, transcripts, features).join(
        panel_variants.select("variant_key").unique(), on="variant_key", how="anti"
    )
    records = adapters.utr_mpra(located, effects, context_map, fdr=fdr, version=version).filter(
        pl.col("status").is_in(PRESENT)
    )
    return located, records
