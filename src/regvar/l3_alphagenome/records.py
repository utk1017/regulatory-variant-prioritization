"""Turn cached AlphaGenome scores into EvidenceRecords, one per request and output channel.

A record stands for "AlphaGenome's prediction for context X", made with condition C at match
quality q, so predictions and lab results in the same context line up for calibration. Tracks
of one output in one condition are averaged; their spread is kept as a reliability covariate,
not as a standard error (it is not sampling error).
"""

from __future__ import annotations

import polars as pl

from regvar.l1_evidence.common import provenance
from regvar.l3_alphagenome.cache import CALL_KEYS, CallStatus
from regvar.l3_alphagenome.conditions import USABLE, Imputation
from regvar.l3_alphagenome.plan import Unscored
from regvar.schema import AbsenceReason, Status, conform_evidence, empty_evidence

KEYS = ["variant_key", "gene_id"]
REQUEST_KEYS = [*KEYS, "alphagenome_modality", "context_curie"]

# Output channel -> AlphaGenome modality; signed channels report alt-vs-ref direction.
CHANNEL_MODALITY = {
    "dnase": "alphagenome_activity",
    "atac": "alphagenome_activity",
    "cage": "alphagenome_activity",
    "rna_seq": "alphagenome_expression",
    "polyadenylation": "alphagenome_expression",
    "splice_sites": "alphagenome_splicing",
    "splice_site_usage": "alphagenome_splicing",
    "splice_junctions": "alphagenome_splicing",
}
SIGNED_CHANNELS = frozenset({"dnase", "atac", "cage", "rna_seq"})
LOCAL_CHANNELS = frozenset({"dnase", "atac", "cage"})  # scored around the variant, not per gene


def channel() -> pl.Expr:
    return (
        pl.when(pl.col("variant_scorer").str.contains("(?i)polyadenylation"))
        .then(pl.lit("polyadenylation"))
        .otherwise(pl.col("output_type").str.to_lowercase())
    )


def summarise(scores: pl.DataFrame | pl.LazyFrame) -> pl.DataFrame:
    """One row per call and channel: mean over usable tracks, their spread and imputation.

    Accepts a lazy frame so the cache's track rows are filtered while they are read.
    """
    tracks = (
        scores.lazy()
        .with_columns(channel=channel())
        .filter(
            pl.col("imputation_mode").is_in(USABLE)
            & pl.col("channel").is_in(list(CHANNEL_MODALITY))
            & pl.when(pl.col("channel").is_in(list(LOCAL_CHANNELS)))
            .then(pl.col("score_gene_id").is_null())  # local scores have no gene
            .otherwise(pl.col("score_gene_id") == pl.col("gene_id"))  # gene scores: target only
        )
    )
    observed = Imputation.OBSERVED.value
    summary = tracks.group_by(*CALL_KEYS, "channel").agg(
        effect=pl.col("raw_score").mean(),
        track_sd=pl.col("raw_score").std(),
        n_tracks=pl.len(),
        imputation=pl.when((pl.col("imputation_mode") == observed).all())
        .then(pl.lit(observed))
        .when((pl.col("imputation_mode") != observed).all())
        .then(pl.lit(Imputation.SUPPORTED.value))
        .otherwise(pl.lit("mixed")),
        method=pl.col("variant_scorer").first(),
    )
    return summary.collect(engine="streaming")


def build_records(
    planned: pl.DataFrame,
    summaries: pl.DataFrame,
    calls: pl.DataFrame,
    cache_calls: pl.DataFrame,
    *,
    dataset_version: str,
) -> pl.DataFrame:
    """Present records for scored requests, one ``absent`` record for every other request.

    ``planned``: requests with windows (plan.calls); ``calls``: the planned calls (for positions);
    ``cache_calls``: latest status per call from the cache.
    """
    scored = planned.filter(pl.col("unscored").is_null())
    centre = calls.select(
        *CALL_KEYS,
        "gene_coverage",
        offset=pl.col("pos") - (pl.col("window_start") + pl.col("window_end")) // 2,
    )
    present = (
        scored.join(summaries, on=CALL_KEYS)
        .filter(
            pl.col("channel").replace_strict(CHANNEL_MODALITY) == pl.col("alphagenome_modality")
        )
        .join(centre, on=CALL_KEYS, how="left")
        .select(
            *KEYS,
            "alphagenome_modality",
            "context_curie",
            "channel",
            "match_quality",
            "effect",
            status=pl.lit(Status.OBSERVED_POSITIVE.value),
            method="method",
            species=pl.lit("human"),
            extra=pl.struct(
                "condition",
                "role",
                "imputation",
                "n_tracks",
                "track_sd",
                "window_start",
                "gene_coverage",
                variant_offset="offset",
                signed=pl.col("channel").is_in(list(SIGNED_CHANNELS)),
            ).struct.json_encode(),
        )
    )
    status = cache_calls.select(*CALL_KEYS, call_status="status").unique(CALL_KEYS, keep="last")
    absent = (
        planned.join(present.select(REQUEST_KEYS).unique(), on=REQUEST_KEYS, how="anti")
        .join(status, on=CALL_KEYS, how="left", nulls_equal=True)
        .select(
            *KEYS,
            "alphagenome_modality",
            "context_curie",
            "match_quality",
            channel=pl.lit("none"),
            status=pl.lit(Status.ABSENT.value),
            absence_reason=pl.when(pl.col("unscored") == Unscored.NO_WINDOW)
            .then(pl.lit(AbsenceReason.UNTESTABLE.value))
            .when(pl.col("unscored").is_not_null())
            .then(pl.lit(AbsenceReason.NOT_COVERED.value))
            .when(pl.col("call_status") == CallStatus.OK)
            .then(pl.lit(AbsenceReason.NOT_COVERED.value))  # scored, but no usable track
            .otherwise(pl.lit(AbsenceReason.QUERY_FAILED.value)),
            extra=pl.struct("condition", "role", "unscored").struct.json_encode(),
        )
    )
    frames = [
        conform_evidence(
            part.drop("alphagenome_modality").with_columns(
                **provenance(modality, "alphagenome", dataset_version)
            )
        )
        for frame in (present, absent)
        for modality in sorted(set(CHANNEL_MODALITY.values()))
        if (part := frame.filter(pl.col("alphagenome_modality") == modality)).height
    ]
    return pl.concat(frames) if frames else empty_evidence()
