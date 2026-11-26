"""Kircher et al. 2019 saturation-mutagenesis MPRA (Nat Commun 10:3583).

The release table has one row per variant x element condition (several elements were assayed
under more than one condition: two libraries, time points, cell lines or co-transfected factors).
Effects are log2 expression changes of the alt allele from a linear model, with p-values.
"""

from __future__ import annotations

from pathlib import Path

import polars as pl
from scipy.stats import norm

from regvar.genome import is_snv_expr, variant_key_expr

# Release condition label -> regulatory element it measures (GRCh38).
# "GP1BA" is the release's label for the GP1BB promoter: its coordinates are on chr22 (GP1BB),
# not chr17 (GP1BA).
CONDITION_ELEMENT: dict[str, str] = {
    "F9": "F9",
    "FOXE1": "FOXE1",
    "GP1BA": "GP1BB",
    "HBB": "HBB",
    "HBG1": "HBG1",
    "HNF4A": "HNF4A",
    "LDLR": "LDLR",
    "LDLR.2": "LDLR",
    "MSMB": "MSMB",
    "PKLR-24h": "PKLR",
    "PKLR-48h": "PKLR",
    "TERT-GAa": "TERT",
    "TERT-GBM": "TERT",
    "TERT-GSc": "TERT",
    "TERT-HEK": "TERT",
    "ZRSh-13": "ZRS",
    "ZRSh-13h2": "ZRS",
    "BCL11A": "BCL11A",
    "IRF4": "IRF4",
    "IRF6": "IRF6",
    "MYCrs11986220": "MYC_rs11986220",
    "MYCrs6983267": "MYC_rs6983267",
    "RET": "RET",
    "SORT1": "SORT1",
    "SORT1.2": "SORT1",
    "SORT1-flip": "SORT1",
    "TCF7L2": "TCF7L2",
    "UC88": "UC88",
    "ZFAND3": "ZFAND3",
}

# Smallest p-value carried into the z-score, to keep standard errors finite.
_MIN_P = 1e-300


def parse(path: Path) -> pl.DataFrame:
    """GRCh38 SNV effects, one row per variant x condition.

    Columns: variant_key, chrom, pos, ref, alt, element, condition, effect (log2, alt vs ref),
    se, pvalue, barcodes, dna_count, rna_count.
    """
    raw = pl.read_csv(path, separator="\t", infer_schema_length=0)
    unknown = set(raw["Element"].unique()) - CONDITION_ELEMENT.keys()
    if unknown:
        raise ValueError(f"Unmapped Kircher conditions: {sorted(unknown)}")
    table = (
        raw.filter((pl.col("Release") == "GRCh38") & is_snv_expr("Ref", "Alt"))
        .select(
            chrom=pl.col("Chrom"),
            pos=pl.col("Pos").cast(pl.Int64),
            ref=pl.col("Ref"),
            alt=pl.col("Alt"),
            condition=pl.col("Element"),
            element=pl.col("Element").replace_strict(CONDITION_ELEMENT),
            effect=pl.col("Coefficient").cast(pl.Float64),
            pvalue=pl.col("pValue").cast(pl.Float64),
            barcodes=pl.col("Barcodes").cast(pl.Int64),
            dna_count=pl.col("DNA").cast(pl.Int64),
            rna_count=pl.col("RNA").cast(pl.Int64),
        )
        .with_columns(variant_key=variant_key_expr())
    )
    # SE recovered from the two-sided p-value of the coefficient: se = |effect| / z.
    # A zero effect or p == 1 carries no information about the SE, so it stays missing.
    z = pl.Series("z", norm.isf(table["pvalue"].clip(_MIN_P, 1.0).to_numpy() / 2))
    table = (
        table.with_columns(z)
        .with_columns(
            se=pl.when((pl.col("effect") != 0) & (pl.col("pvalue") < 1))
            .then(pl.col("effect").abs() / pl.col("z"))
            .otherwise(None)
        )
        .drop("z")
    )
    return table.select(
        "variant_key",
        "chrom",
        "pos",
        "ref",
        "alt",
        "element",
        "condition",
        "effect",
        "se",
        "pvalue",
        "barcodes",
        "dna_count",
        "rna_count",
    )


def element_regions(effects: pl.DataFrame) -> pl.DataFrame:
    """Assayed span of each element (GRCh38, 1-based inclusive)."""
    return (
        effects.group_by("element", "chrom")
        .agg(start=pl.col("pos").min(), end=pl.col("pos").max(), n_snvs=pl.len())
        .sort("chrom", "start")
    )
