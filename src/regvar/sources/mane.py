"""MANE Select transcripts (Ensembl GFF3, GRCh38): one canonical transcript per gene.

Region classes are defined on these transcripts, so every variant gets the same structural
context regardless of which transcripts a source annotates.
"""

from __future__ import annotations

from pathlib import Path

import polars as pl

from regvar.genome import chrom_expr

FEATURES = ("exon", "CDS", "five_prime_UTR", "three_prime_UTR")
_GFF_COLUMNS = ["chrom", "source", "feature", "start", "end", "score", "strand", "phase", "attrs"]


def _attr(name: str) -> pl.Expr:
    return pl.col("attrs").str.extract(rf"(?:^|;){name}=([^;]+)", 1)


def _unversioned(column: str) -> pl.Expr:
    return pl.col(column).str.replace(r"\.\d+$", "")


def parse_gff(path: Path) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Return (transcripts, features) for MANE Select transcripts.

    transcripts: gene_id, gene_symbol, transcript_id, chrom, strand, start, end, tss, tes
    features: gene_id, feature (exon / CDS / five_prime_UTR / three_prime_UTR), start, end
    Coordinates are 1-based inclusive; ``tss``/``tes`` respect the strand.
    """
    raw = pl.read_csv(
        path,
        separator="\t",
        comment_prefix="#",
        has_header=False,
        new_columns=_GFF_COLUMNS,
        schema_overrides={"start": pl.Int64, "end": pl.Int64},
        quote_char=None,
    )
    select = raw.filter(
        pl.col("feature").is_in(["transcript", *FEATURES])
        & _attr("tag").str.contains("MANE_Select")
    ).with_columns(
        chrom=chrom_expr(),
        gene_id=_attr("gene_id").str.replace(r"\.\d+$", ""),
        gene_symbol=_attr("gene_name"),
        transcript_id=_attr("transcript_id").str.replace(r"\.\d+$", ""),
    )
    transcripts = (
        select.filter(pl.col("feature") == "transcript")
        .select("gene_id", "gene_symbol", "transcript_id", "chrom", "strand", "start", "end")
        .with_columns(
            tss=pl.when(pl.col("strand") == "+").then(pl.col("start")).otherwise(pl.col("end")),
            tes=pl.when(pl.col("strand") == "+").then(pl.col("end")).otherwise(pl.col("start")),
        )
    )
    duplicated = transcripts.filter(pl.col("gene_id").is_duplicated())
    if duplicated.height:
        raise ValueError(f"Several MANE Select transcripts per gene: {duplicated['gene_id'][:5]}")
    features = select.filter(pl.col("feature").is_in(FEATURES)).select(
        "gene_id", "feature", "start", "end"
    )
    return transcripts, features


def parse_summary(path: Path) -> pl.DataFrame:
    """Gene identifiers for MANE Select genes: gene_id, gene_symbol, hgnc_id, entrez_id."""
    raw = pl.read_csv(path, separator="\t", infer_schema_length=0)
    return raw.filter(pl.col("MANE_status") == "MANE Select").select(
        gene_id=_unversioned("Ensembl_Gene"),
        gene_symbol=pl.col("symbol"),
        hgnc_id=pl.col("HGNC_ID"),
        entrez_id=pl.col("#NCBI_GeneID").str.replace("GeneID:", ""),
    )
