"""Region classes and gene windows, defined on each gene's MANE Select transcript."""

from __future__ import annotations

import duckdb
import polars as pl

from regvar.config import RegionsConfig
from regvar.schema import RegionClass

_KEYS = ["gene_id", "chrom", "pos"]


def _flag(name: str) -> pl.Expr:
    return pl.col(name).fill_null(False)


def gene_windows(transcripts: pl.DataFrame, promoter_bp: int) -> pl.DataFrame:
    """Core regulatory window per gene: promoter (upstream of the TSS) through the transcript end.

    Columns: gene_id, gene_symbol, chrom, start, end (1-based inclusive).
    """
    plus = pl.col("strand") == "+"
    return transcripts.select(
        "gene_id",
        "gene_symbol",
        "chrom",
        start=pl.when(plus).then(pl.col("start") - promoter_bp).otherwise(pl.col("start")),
        end=pl.when(plus).then(pl.col("end")).otherwise(pl.col("end") + promoter_bp),
    ).with_columns(pl.col("start").clip(lower_bound=1))


def classify(
    positions: pl.DataFrame,
    transcripts: pl.DataFrame,
    features: pl.DataFrame,
    config: RegionsConfig,
) -> pl.DataFrame:
    """Add region_class and tss_distance to a gene_id/chrom/pos table.

    tss_distance is signed along the transcript: negative upstream of the TSS, positive downstream.
    """
    keys = positions.select(_KEYS).unique().sort("pos")
    tx = transcripts.select(
        "gene_id", "strand", "tss", tx_start=pl.col("start"), tx_end=pl.col("end")
    )
    flags = keys
    for feature, column in (
        ("CDS", "in_cds"),
        ("five_prime_UTR", "in_utr5"),
        ("three_prime_UTR", "in_utr3"),
        ("exon", "in_exon"),
    ):
        flags = flags.join(_containing(keys, features, feature, column), on=_KEYS, how="left")
    classified = (
        keys.join(tx, on="gene_id", how="left")
        .join(flags, on=_KEYS, how="left")
        .join(_exon_distance(keys, features), on=_KEYS, how="left")
    )
    plus = pl.col("strand") == "+"
    upstream = (
        pl.when(plus).then(pl.col("tss") - pl.col("pos")).otherwise(pl.col("pos") - pl.col("tss"))
    )
    in_transcript = pl.col("pos").is_between(pl.col("tx_start"), pl.col("tx_end"))
    region = (
        pl.when(_flag("in_cds"))
        .then(pl.lit(RegionClass.CODING.value))
        .when(_flag("in_utr5"))
        .then(pl.lit(RegionClass.UTR5.value))
        .when(_flag("in_utr3"))
        .then(pl.lit(RegionClass.UTR3.value))
        .when(_flag("in_exon"))
        .then(pl.lit(RegionClass.CODING.value))  # exonic but unannotated: never regulatory
        .when(in_transcript & (pl.col("exon_distance") <= config.splice_window_bp))
        .then(pl.lit(RegionClass.SPLICE_ADJACENT.value))
        .when(in_transcript & (pl.col("exon_distance") <= config.intron_proximal_bp))
        .then(pl.lit(RegionClass.INTRON_PROXIMAL.value))
        .when(in_transcript)
        .then(pl.lit(RegionClass.INTRON_DEEP.value))
        .when((upstream > 0) & (upstream <= config.promoter_bp))
        .then(pl.lit(RegionClass.PROMOTER.value))
        .otherwise(pl.lit(RegionClass.DISTAL.value))
    )
    result = classified.select(*_KEYS, region_class=region, tss_distance=-upstream)
    return positions.join(result, on=_KEYS, how="left")


def _features_of(features: pl.DataFrame, feature: str) -> pl.DataFrame:
    return (
        features.filter(pl.col("feature") == feature)
        .select("gene_id", "start", "end")
        .sort("start")
    )


def _containing(
    keys: pl.DataFrame, features: pl.DataFrame, feature: str, column: str
) -> pl.DataFrame:
    """Whether each position lies in a feature of its gene's MANE transcript.

    Features of one type never overlap within a transcript, so the last feature starting at or
    before the position is the only candidate: a sorted as-of join, linear in the inputs.
    """
    nearest = keys.join_asof(
        _features_of(features, feature),
        left_on="pos",
        right_on="start",
        by="gene_id",
        strategy="backward",
        check_sortedness=False,
    )
    return nearest.select(*_KEYS, **{column: (pl.col("end") >= pl.col("pos")).fill_null(False)})


def _exon_distance(keys: pl.DataFrame, features: pl.DataFrame) -> pl.DataFrame:
    """Distance from each position to the nearest exon boundary of its gene (0 inside an exon)."""
    exons = _features_of(features, "exon")
    previous = keys.join_asof(
        exons,
        left_on="pos",
        right_on="start",
        by="gene_id",
        strategy="backward",
        check_sortedness=False,
    ).select(*_KEYS, previous_end=pl.col("end"))
    following = keys.join_asof(
        exons.select("gene_id", next_start=pl.col("start")),
        left_on="pos",
        right_on="next_start",
        by="gene_id",
        strategy="forward",
        check_sortedness=False,
    ).select(*_KEYS, "next_start")
    return previous.join(following, on=_KEYS).select(
        *_KEYS,
        exon_distance=pl.min_horizontal(
            (pl.col("pos") - pl.col("previous_end")).clip(lower_bound=0),
            pl.col("next_start") - pl.col("pos"),
        ),
    )


def protein_or_splice_positions(
    positions: pl.DataFrame,
    transcripts: pl.DataFrame,
    features: pl.DataFrame,
    splice_window_bp: int,
) -> pl.DataFrame:
    """Positions that are coding, or splice-adjacent, in ANY gene's MANE transcript.

    A variant can sit in one gene's promoter or UTR while being a coding change in a neighbouring
    or overlapping gene (e.g. the SCO2/TYMP locus). Such positions are not regulatory candidates.
    Returns the distinct chrom/pos of the input that fall in a coding exon or within
    ``splice_window_bp`` of any exon boundary (intronic side).
    """
    located = features.join(
        transcripts.select("gene_id", "chrom", tx_start=pl.col("start"), tx_end=pl.col("end")),
        on="gene_id",
    )
    cds = located.filter(pl.col("feature") == "CDS").select("chrom", "start", "end")
    exons = located.filter(pl.col("feature") == "exon")
    # Only internal boundaries are splice sites: the transcript's outer ends are the TSS and the
    # polyadenylation end, and masking next to them would wrongly remove the core promoter.
    splice = pl.concat(
        [
            exons.filter(pl.col("start") > pl.col("tx_start")).select(
                "chrom", start=pl.col("start") - splice_window_bp, end=pl.col("start") - 1
            ),
            exons.filter(pl.col("end") < pl.col("tx_end")).select(
                "chrom", start=pl.col("end") + 1, end=pl.col("end") + splice_window_bp
            ),
        ]
    )
    masked = pl.concat([cds, splice])
    keys = positions.select("chrom", "pos").unique()
    with duckdb.connect() as connection:
        connection.register("keys", keys.to_arrow())
        connection.register("masked", masked.to_arrow())
        result: pl.DataFrame = connection.sql(
            "SELECT DISTINCT k.chrom, k.pos FROM keys k JOIN masked m "
            "ON k.chrom = m.chrom AND k.pos BETWEEN m.start AND m.end"
        ).pl()
    return result
