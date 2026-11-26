"""Points baseline in the ClinGen SVI style (supporting 1, moderate 2, strong 4).

Criteria (each counted once per variant):
- functional assay (MPRA, 3'UTR MPRA, SpliceVarDB) in a relevant context: a positive result in
  the disease direction scores ``functional_positive`` (PS3-like); otherwise a well-powered
  null scores ``functional_null`` (BS3-like);
- eQTL in a relevant tissue, positive in the disease direction: ``eqtl_positive``;
- computational, applied once (PP3 / BP4): conserved position (phyloP) or a gap-filling
  AlphaGenome RNA-seq effect in the disease direction gives +1; otherwise a neutral position or
  uniformly negligible AlphaGenome effects give -1.
Allele frequency is never used (benign labels are partly frequency-based).
"""

from __future__ import annotations

import polars as pl

from regvar.config import PointsConfig
from regvar.schema import Status

KEYS = ["variant_key", "gene_id"]
FUNCTIONAL = ("mpra", "mpra_utr", "splicing_assay")
DIRECTION = {"loss_of_function": -1, "gain_of_function": 1, "unknown": 0}


def disease_direction() -> pl.Expr:
    """+1 / -1 for the disease direction of the variant's gene, 0 when unknown."""
    return pl.col("mechanism").replace_strict(DIRECTION, default=0, return_dtype=pl.Int64)


def in_disease_direction() -> pl.Expr:
    """An unsigned effect, or an unknown mechanism, counts as being in the disease direction."""
    return (
        ~pl.col("signed")
        | (pl.col("direction") == 0)
        | (pl.col("effect").sign() == pl.col("direction"))
    )


def points_baseline(
    variants: pl.DataFrame, measurements: pl.DataFrame, config: PointsConfig
) -> pl.DataFrame:
    """Per variant: points_functional, points_eqtl, points_computational, points_total."""
    records = measurements.filter(pl.col("scoring_use")).join(
        variants.select(*KEYS, direction=disease_direction()), on=KEYS
    )
    relevant = pl.col("relevance_level") < 2
    positive = pl.col("status") == Status.OBSERVED_POSITIVE.value
    functional = (
        records.filter(pl.col("modality").is_in(FUNCTIONAL) & relevant)
        .group_by(KEYS)
        .agg(
            pos=(positive & in_disease_direction()).any(),
            null=(
                (pl.col("status") == Status.TESTED_NULL.value)
                & (pl.col("power") >= config.null_min_power)
            ).any(),
        )
        .select(
            *KEYS,
            points_functional=pl.when(pl.col("pos"))
            .then(pl.lit(config.functional_positive))
            .when(pl.col("null"))
            .then(pl.lit(config.functional_null))
            .otherwise(pl.lit(0)),
        )
    )
    eqtl = (
        records.filter((pl.col("modality") == "eqtl") & relevant)
        .group_by(KEYS)
        .agg(pos=(positive & in_disease_direction()).any())
        .select(
            *KEYS,
            points_eqtl=pl.when(pl.col("pos")).then(pl.lit(config.eqtl_positive)).otherwise(0),
        )
    )
    alphagenome = (
        records.filter(pl.col("kind") == "alphagenome")
        .group_by(KEYS)
        .agg(
            ag_pp3=(
                (pl.col("channel") == "rna_seq")
                & in_disease_direction()
                & (pl.col("effect").abs() >= config.pp3_alphagenome)
            ).any(),
            ag_bp4=(pl.col("effect").abs() < config.bp4_alphagenome).all(),
        )
    )
    computational = (
        variants.select(*KEYS, "phylop")
        .join(alphagenome, on=KEYS, how="left")
        .select(
            *KEYS,
            pp3=(pl.col("phylop") >= config.pp3_phylop).fill_null(False)
            | pl.col("ag_pp3").fill_null(False),
            bp4=(pl.col("phylop") < config.bp4_phylop).fill_null(False)
            | pl.col("ag_bp4").fill_null(False),
        )
        .select(
            *KEYS,
            points_computational=pl.when(pl.col("pp3"))
            .then(pl.lit(1))
            .when(pl.col("bp4"))
            .then(pl.lit(-1))
            .otherwise(pl.lit(0)),
        )
    )
    return (
        variants.select(KEYS)
        .join(functional, on=KEYS, how="left")
        .join(eqtl, on=KEYS, how="left")
        .join(computational, on=KEYS, how="left")
        .with_columns(pl.col("^points_.*$").fill_null(0).cast(pl.Int64))
        .with_columns(
            points_total=pl.col("points_functional")
            + pl.col("points_eqtl")
            + pl.col("points_computational")
        )
    )
