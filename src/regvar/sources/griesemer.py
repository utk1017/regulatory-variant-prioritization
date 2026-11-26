"""Griesemer et al. 2021 3'UTR MPRA (MPRAu; Cell 184:5247), via the MPRAVarDB repository copy.

Table 1 holds per-variant allelic skew (log2 alt/ref reporter mRNA) with SE, p and BH-adjusted p
in six cell lines; table 2 maps variants to GRCh37 coordinates. Coordinates are lifted to GRCh38;
variants that do not lift uniquely to the + strand are dropped.
"""

from __future__ import annotations

from pathlib import Path

import polars as pl

from regvar.genome import is_snv_expr, variant_key_expr

CELL_LINES = ("HEK293FT", "HEPG2", "HMEC", "K562", "GM12878", "SKNSH")


def _read(path: Path) -> pl.DataFrame:
    frame = pl.read_csv(path, infer_schema_length=0)
    return frame.rename({frame.columns[0]: frame.columns[0].lstrip("﻿")})


def _lift(positions: pl.DataFrame, chain: Path) -> pl.DataFrame:
    from pyliftover import LiftOver

    lift = LiftOver(str(chain))
    rows = []
    for chrom, pos in positions.select("chrom", "pos").rows():
        hits = lift.convert_coordinate(f"chr{chrom}", pos - 1)
        if hits and len(hits) == 1 and hits[0][2] == "+" and hits[0][0] == f"chr{chrom}":
            rows.append((chrom, pos, hits[0][1] + 1))
    return pl.DataFrame(rows, schema=["chrom", "pos", "pos38"], orient="row")


def parse(effects_path: Path, oligos_path: Path, chain: Path) -> pl.DataFrame:
    """Columns: variant_key, chrom, pos, ref, alt (GRCh38), cell_line, effect, se, p, qvalue."""
    oligos = (
        _read(oligos_path)
        .filter(pl.col("tag") == "ref")
        .select(
            "mpra_variant_id",
            chrom=pl.col("chrom"),
            pos=pl.col("var_start").cast(pl.Int64, strict=False),  # "NA" on duplicate oligos
            ref=pl.col("ref_allele"),
            alt=pl.col("alt_allele"),
        )
        .filter(is_snv_expr() & pl.col("pos").is_not_null())
        .unique("mpra_variant_id")
    )
    lifted = _lift(oligos.select("chrom", "pos").unique(), chain)
    located = (
        oligos.join(lifted, on=["chrom", "pos"])
        .with_columns(pos=pl.col("pos38"))
        .with_columns(variant_key=variant_key_expr())
        .drop("pos38")
    )
    effects = _read(effects_path)
    long = pl.concat(
        effects.select(
            "mpra_variant_id",
            cell_line=pl.lit(cell),
            effect=pl.col(f"log2FoldChange_Skew_{cell}").cast(pl.Float64, strict=False),
            se=pl.col(f"lfcSE_Skew_{cell}").cast(pl.Float64, strict=False),
            pvalue=pl.col(f"pvalue_Skew_{cell}").cast(pl.Float64, strict=False),
            qvalue=pl.col(f"padj_Skew_{cell}").cast(pl.Float64, strict=False),
        )
        for cell in CELL_LINES
    ).filter(pl.col("effect").is_not_null() & pl.col("se").is_not_null())
    return located.join(long, on="mpra_variant_id").select(
        "variant_key", "chrom", "pos", "ref", "alt", "cell_line", "effect", "se", "pvalue", "qvalue"
    )
