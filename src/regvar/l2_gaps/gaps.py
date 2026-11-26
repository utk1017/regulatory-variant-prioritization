"""Layer 2: availability per modality, evidence strata and the AlphaGenome request list."""

from __future__ import annotations

import polars as pl

from regvar.rules import aggregate_status
from regvar.schema import (
    GAP_REASONS,
    MODALITIES,
    AbsenceReason,
    Resolution,
    SourceType,
    Status,
    computational_fillers,
)

KEYS = ["variant_key", "gene_id"]
PRESENT = [Status.OBSERVED_POSITIVE.value, Status.TESTED_NULL.value]
# Allele-specific functional assays: the only modalities that make a variant "evidence-rich".
# They can test a variant at any population frequency. QTL studies (eqtl, sqtl) can only test
# common variants, and common labelled variants are benign largely because they are common, so
# counting QTLs here would turn the rich/sparse split into a frequency proxy. QTLs still enter
# the model as evidence; they just do not decide the stratum.
RICH_MODALITIES = ("mpra", "mpra_utr", "splicing_assay")
assert all(
    MODALITIES[name].source_type is SourceType.EXPERIMENTAL
    and MODALITIES[name].resolution is Resolution.ALLELE
    for name in RICH_MODALITIES
)


class Purpose:
    GAP = "gap"  # the lab modalities it stands in for are missing: enters the score
    CALIBRATION = "calibration"  # lab evidence exists: reliability calibration + masking only


def availability(annotated: pl.DataFrame) -> pl.DataFrame:
    """One status per variant, gene and modality, plus the best relevance of present records."""
    status = aggregate_status(annotated)
    best = (
        annotated.filter(pl.col("status").is_in(PRESENT) & pl.col("relevant"))
        .group_by(*KEYS, "modality")
        .agg(
            best_relevance=pl.when((pl.col("relevance") == "primary").any())
            .then(pl.lit("primary"))
            .when((pl.col("relevance") == "secondary").any())
            .then(pl.lit("secondary"))
            .otherwise(pl.lit("not_applicable")),
            n_channels=pl.len(),
        )
    )
    return status.join(best, on=[*KEYS, "modality"], how="left").sort(*KEYS, "modality")


def strata(available: pl.DataFrame, variants: pl.DataFrame) -> pl.DataFrame:
    """Evidence-rich if at least one functional assay (RICH_MODALITIES) has a relevant result.

    Columns: variant_key, gene_id, stratum (rich / sparse), n_lab_modalities, lab_modalities.
    """
    lab = (
        available.filter(
            pl.col("modality").is_in(RICH_MODALITIES) & pl.col("status").is_in(PRESENT)
        )
        .group_by(KEYS)
        .agg(n_lab_modalities=pl.len(), lab_modalities=pl.col("modality").sort().str.join(","))
    )
    return (
        variants.select(KEYS)
        .join(lab, on=KEYS, how="left")
        .with_columns(
            pl.col("n_lab_modalities").fill_null(0),
            pl.col("lab_modalities").fill_null(""),
        )
        .with_columns(
            stratum=pl.when(pl.col("n_lab_modalities") > 0)
            .then(pl.lit("rich"))
            .otherwise(pl.lit("sparse"))
        )
    )


def alphagenome_requests(available: pl.DataFrame) -> pl.DataFrame:
    """Which AlphaGenome outputs each variant needs, and why.

    For each gap-filling modality, ``gap`` when every lab modality it stands in for is a genuine
    gap; ``calibration`` when at least one has a relevant result. A lab modality whose query
    failed blocks both: that is a retry, not a gap.
    """
    gap_values = sorted(r.value for r in GAP_REASONS)
    rows = []
    for computed, lab_modalities in computational_fillers().items():
        lab = available.filter(pl.col("modality").is_in(list(lab_modalities)))
        per_variant = lab.group_by(KEYS).agg(
            any_present=pl.col("status").is_in(PRESENT).any(),
            any_failed=(pl.col("absence_reason") == AbsenceReason.QUERY_FAILED.value).any(),
            all_gaps=(
                (pl.col("status") == Status.ABSENT.value)
                & pl.col("absence_reason").is_in(gap_values)
            ).all(),
        )
        rows.append(
            per_variant.filter(~pl.col("any_failed")).select(
                *KEYS,
                alphagenome_modality=pl.lit(computed),
                fills=pl.lit(",".join(lab_modalities)),
                purpose=pl.when(pl.col("any_present"))
                .then(pl.lit(Purpose.CALIBRATION))
                .when(pl.col("all_gaps"))
                .then(pl.lit(Purpose.GAP))
                .otherwise(pl.lit(None, dtype=pl.Utf8)),
            )
        )
    return (
        pl.concat(rows).filter(pl.col("purpose").is_not_null()).sort(*KEYS, "alphagenome_modality")
    )
