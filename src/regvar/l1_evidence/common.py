"""Helpers shared by the Layer 1 adapters."""

from __future__ import annotations

import polars as pl

from regvar.schema import MODALITIES, AbsenceReason, Status, conform_evidence

KEYS = ["variant_key", "gene_id"]


def provenance(modality: str, dataset: str, version: str) -> dict[str, pl.Expr]:
    """Columns fixed by the modality registry and the source."""
    spec = MODALITIES[modality]
    return {
        "modality": pl.lit(modality),
        "source_type": pl.lit(spec.source_type.value),
        "resolution": pl.lit(spec.resolution.value),
        "dataset": pl.lit(dataset),
        "dataset_version": pl.lit(version),
    }


def complete(
    present: pl.DataFrame,
    variants: pl.DataFrame,
    modality: str,
    *,
    dataset: str,
    version: str,
    reason: pl.Expr | AbsenceReason = AbsenceReason.NOT_COVERED,
    extra: pl.Expr | None = None,
) -> pl.DataFrame:
    """Present records plus one ``absent`` record for every variant-gene without any.

    ``reason`` may be an expression over the variants table (e.g. untestable when rare).
    """
    reason_expr = pl.lit(reason.value) if isinstance(reason, AbsenceReason) else reason
    missing = variants.join(present.select(KEYS).unique(), on=KEYS, how="anti")
    absent = missing.select(
        *KEYS,
        channel=pl.lit(dataset),
        status=pl.lit(Status.ABSENT.value),
        absence_reason=reason_expr,
        extra=extra if extra is not None else pl.lit(None, dtype=pl.Utf8),
        **provenance(modality, dataset, version),
    )
    return pl.concat([conform_evidence(present), conform_evidence(absent)])


def with_bh_qvalues(frame: pl.DataFrame, *, group: str, p: str = "pvalue") -> pl.DataFrame:
    """Add Benjamini-Hochberg q-values computed separately within each ``group``."""
    ranked = (
        frame.with_row_index("_row")
        .sort(group, p, descending=[False, True], nulls_last=True)
        .with_columns(
            _n=pl.col(p).count().over(group),
            _rank=pl.col(p).rank(method="ordinal").over(group),
        )
        .with_columns(_raw=(pl.col(p) * pl.col("_n") / pl.col("_rank")).clip(upper_bound=1.0))
        # rows run from largest to smallest p, so a running minimum gives min over p_j >= p_i
        .with_columns(qvalue=pl.col("_raw").cum_min().over(group))
    )
    return ranked.sort("_row").drop("_row", "_n", "_rank", "_raw")
