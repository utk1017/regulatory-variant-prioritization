"""ENCODE SCREEN Registry V4 candidate cis-regulatory elements (cCREs), GRCh38.

Classes: PLS (promoter-like), pELS / dELS (proximal / distal enhancer-like), CA-H3K4me3,
CA-CTCF, CA-TF, CA (chromatin accessible only), TF (TF-bound only).
"""

from __future__ import annotations

from pathlib import Path

import polars as pl

from regvar.genome import chrom_expr

_COLUMNS = ["chrom", "start0", "end", "rdhs_id", "ccre_id", "ccre_class"]


def parse(path: Path) -> pl.DataFrame:
    """Columns: ccre_id, ccre_class, chrom, start, end (1-based inclusive)."""
    raw = pl.read_csv(
        path,
        separator="\t",
        has_header=False,
        new_columns=_COLUMNS,
        schema_overrides={"start0": pl.Int64, "end": pl.Int64},
    )
    return raw.filter(pl.col("chrom").str.contains(r"^chr(\d+|X|Y)$")).select(
        "ccre_id",
        "ccre_class",
        chrom=chrom_expr(),
        start=pl.col("start0") + 1,
        end=pl.col("end"),
    )


def overlaps(positions: pl.DataFrame, ccres: pl.DataFrame) -> pl.DataFrame:
    """The cCRE containing each chrom/pos, if any: chrom, pos, ccre_id, ccre_class.

    cCREs in the registry do not overlap each other, so the last cCRE starting at or before a
    position is the only candidate (a sorted as-of join instead of an interval cross join).
    """
    keys = positions.select("chrom", "pos").unique().sort("pos")
    starts = ccres.sort("start")
    nearest = keys.join_asof(
        starts, left_on="pos", right_on="start", by="chrom", check_sortedness=False
    )
    return nearest.filter(pl.col("end") >= pl.col("pos")).select(
        "chrom", "pos", "ccre_id", "ccre_class"
    )
