"""Which AlphaGenome calls Layer 3 makes, and which evidence request each call answers.

A *request* is one variant x gene x AlphaGenome modality x context: the gene's disease contexts
for every queued variant (gap filling), and the contexts of the variant's own lab results (so
predictions can be compared with measurements in the same context, for calibration only). A
*call* is one variant x gene x AlphaGenome condition: a single API call returns every output, so
requests that share a condition share a call.
"""

from __future__ import annotations

import polars as pl

from regvar.l3_alphagenome.conditions import MODALITY_OUTPUTS, usable, worst_quality
from regvar.l3_alphagenome.windows import place_window
from regvar.schema import MatchQuality, Status, computational_fillers

KEYS = ["variant_key", "gene_id"]
PRESENT = [Status.OBSERVED_POSITIVE.value, Status.TESTED_NULL.value]
CALL_KEYS = ["variant_key", "gene_id", "condition", "window_start"]


class Role:
    DISEASE_PRIMARY = "disease_primary"
    LAB = "lab"
    DISEASE_SECONDARY = "disease_secondary"


PRIORITY = {Role.DISEASE_PRIMARY: 1, Role.LAB: 2, Role.DISEASE_SECONDARY: 3}
TRAINING_PRIORITY = 4  # stage-1 training variants are scored last
TRAINING = "training"


def training_queue(training_evidence: pl.DataFrame) -> pl.DataFrame:
    """Queue rows for stage-1 training variants: each needs the AlphaGenome modalities its lab
    results stand for, with purpose ``training`` (never part of a score)."""
    contexts = lab_contexts(training_evidence)
    return (
        contexts.select(*KEYS, "alphagenome_modality")
        .unique()
        .with_columns(fills=pl.lit(""), purpose=pl.lit(TRAINING))
    )


class Unscored:
    """Why a request gets no call (recorded as absent evidence, never as a failed query)."""

    NO_CONDITION = "no_condition"  # AlphaGenome has no condition for this context
    EXPLORATORY_ONLY = "exploratory_only"  # the condition's tracks for this output are exploratory
    NO_WINDOW = "no_window"  # variant and gene do not fit in one window


def lab_contexts(evidence: pl.DataFrame) -> pl.DataFrame:
    """Contexts where a variant has a lab result an AlphaGenome modality stands in for.

    Columns: variant_key, gene_id, alphagenome_modality, context_curie.
    """
    filled_by = {lab: ag for ag, labs in computational_fillers().items() for lab in labs}
    return (
        evidence.filter(
            pl.col("modality").is_in(list(filled_by))
            & pl.col("status").is_in(PRESENT)
            & pl.col("context_curie").is_not_null()
        )
        .select(
            *KEYS,
            alphagenome_modality=pl.col("modality").replace_strict(filled_by),
            context_curie="context_curie",
        )
        .unique()
    )


def windows(
    variants: pl.DataFrame, gene_spans: pl.DataFrame, width: int, margin: int
) -> pl.DataFrame:
    """variant_key, gene_id, chrom, pos, ref, alt, window_start, window_end, gene_coverage.

    ``gene_spans`` has gene_id, start, end, tss. Window columns are null when no window exists.
    """
    joined = variants.select(*KEYS, "chrom", "pos", "ref", "alt").join(
        gene_spans.select("gene_id", gene_start="start", gene_end="end", gene_tss="tss"),
        on="gene_id",
        how="left",
    )
    placed = [
        place_window(pos, start, end, tss, width, margin) if start is not None else None
        for pos, start, end, tss in joined.select(
            "pos", "gene_start", "gene_end", "gene_tss"
        ).rows()
    ]
    return joined.drop("gene_start", "gene_end", "gene_tss").with_columns(
        window_start=pl.Series([w[0] if w else None for w in placed], dtype=pl.Int64),
        window_end=pl.Series([w[1] if w else None for w in placed], dtype=pl.Int64),
        gene_coverage=pl.Series([w[2] if w else None for w in placed], dtype=pl.Utf8),
    )


def requests(
    queues: pl.DataFrame,
    gene_contexts: pl.DataFrame,
    lab: pl.DataFrame,
    matched: pl.DataFrame,
    context_map: pl.DataFrame,
    supported: pl.DataFrame,
    fallback: pl.DataFrame,
    *,
    include_secondary: bool = True,
) -> pl.DataFrame:
    """One row per variant, gene, AlphaGenome modality and context.

    Columns: variant_key, gene_id, alphagenome_modality, purpose, role, context_curie,
    alphagenome_curie, condition, match_quality, unscored (null when the request is scored).
    """
    relevances = ["primary", "secondary"] if include_secondary else ["primary"]
    disease = queues.join(
        gene_contexts.filter(pl.col("relevance").is_in(relevances)).select(
            "gene_id", "context_curie", "relevance"
        ),
        on="gene_id",
    ).select(
        *KEYS,
        "alphagenome_modality",
        "purpose",
        "context_curie",
        role=pl.when(pl.col("relevance") == "primary")
        .then(pl.lit(Role.DISEASE_PRIMARY))
        .otherwise(pl.lit(Role.DISEASE_SECONDARY)),
        alphagenome_curie="context_curie",
        base_quality=pl.lit(MatchQuality.EXACT.value),
    )
    lab_map = context_map.select(
        "context_curie",
        alphagenome_curie=pl.col("alphagenome_ontology_curie").replace("", None),
        base_quality=pl.col("match_quality"),
    ).unique("context_curie")
    from_lab = (
        lab.join(
            queues.select(*KEYS, "alphagenome_modality", "purpose"),
            on=[*KEYS, "alphagenome_modality"],
        )
        .join(lab_map, on="context_curie", how="left")
        .select(
            *KEYS,
            "alphagenome_modality",
            "purpose",
            "context_curie",
            role=pl.lit(Role.LAB),
            alphagenome_curie=pl.coalesce("alphagenome_curie", "context_curie"),
            base_quality=pl.col("base_quality").fill_null(MatchQuality.EXACT.value),
        )
    )
    combined = (
        pl.concat([disease, from_lab])
        .with_columns(
            priority=pl.when(pl.col("purpose") == TRAINING)
            .then(pl.lit(TRAINING_PRIORITY, dtype=pl.Int64))
            .otherwise(pl.col("role").replace_strict(PRIORITY, return_dtype=pl.Int64))
        )
        .sort("priority")
        .unique([*KEYS, "alphagenome_modality", "context_curie"], keep="first")
        .join(
            matched.select(
                alphagenome_curie="context_curie",
                condition="condition",
                map_quality="match_quality",
            ),
            on="alphagenome_curie",
            how="left",
        )
    )
    usable_pairs = pl.concat(
        supported.filter(usable(supported, modality)).select(
            "condition", alphagenome_modality=pl.lit(modality)
        )
        for modality in MODALITY_OUTPUTS
    ).with_columns(is_usable=pl.lit(True))
    resolved = (
        combined.join(usable_pairs, on=["condition", "alphagenome_modality"], how="left")
        .join(
            fallback.select(
                "gene_id",
                fallback_condition="condition",
                fallback_quality="match_quality",
                alphagenome_modality=pl.lit("alphagenome_splicing"),
            ),
            on=["gene_id", "alphagenome_modality"],
            how="left",
        )
        .with_columns(
            use_fallback=pl.col("condition").is_not_null()
            & pl.col("is_usable").is_null()
            & pl.col("fallback_condition").is_not_null()
            & (pl.col("role") != Role.LAB)
        )
    )
    qualities = [
        worst_quality(base, mapped, *([fb] if use else []))
        for base, mapped, fb, use in resolved.select(
            "base_quality", "map_quality", "fallback_quality", "use_fallback"
        ).rows()
    ]
    return (
        resolved.with_columns(
            condition=pl.when(pl.col("use_fallback"))
            .then(pl.col("fallback_condition"))
            .otherwise(pl.col("condition")),
            match_quality=pl.Series(qualities, dtype=pl.Utf8),
            unscored=pl.when(pl.col("condition").is_null())
            .then(pl.lit(Unscored.NO_CONDITION))
            .when(pl.col("is_usable").is_null() & ~pl.col("use_fallback"))
            .then(pl.lit(Unscored.EXPLORATORY_ONLY))
            .otherwise(pl.lit(None, dtype=pl.Utf8)),
        )
        .select(
            *KEYS,
            "alphagenome_modality",
            "purpose",
            "role",
            "priority",
            "context_curie",
            "alphagenome_curie",
            "condition",
            "match_quality",
            "unscored",
        )
        .sort(*KEYS, "alphagenome_modality", "priority", "context_curie")
    )


def calls(planned: pl.DataFrame, placed: pl.DataFrame) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Attach windows to the requests and derive the unique calls.

    Returns (requests with window_start / window_end and a no_window reason where needed,
    calls: variant_key, gene_id, condition, window_start, window_end, chrom, pos, ref, alt,
    gene_coverage, priority), ordered by priority so a partial run covers primary contexts first.
    """
    with_windows = planned.join(
        placed.select(*KEYS, "window_start", "window_end"), on=KEYS, how="left"
    ).with_columns(
        unscored=pl.when(pl.col("unscored").is_null() & pl.col("window_start").is_null())
        .then(pl.lit(Unscored.NO_WINDOW))
        .otherwise(pl.col("unscored"))
    )
    unique_calls = (
        with_windows.filter(pl.col("unscored").is_null())
        .group_by(CALL_KEYS)
        .agg(pl.col("window_end").first(), priority=pl.col("priority").min())
        .join(placed.select(*KEYS, "chrom", "pos", "ref", "alt", "gene_coverage"), on=KEYS)
        .sort("priority", "variant_key", "condition")
    )
    return with_windows, unique_calls
