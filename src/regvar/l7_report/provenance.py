"""Provenance icons per variant and modality, and warning flags."""

from __future__ import annotations

import polars as pl

from regvar.schema import AbsenceReason, Status

KEYS = ["variant_key", "gene_id"]
LAB = ("mpra", "mpra_utr", "eqtl", "sqtl", "splicing_assay", "crispr")
ALPHAGENOME = ("alphagenome_activity", "alphagenome_expression", "alphagenome_splicing")
ICONS = {
    "observed": "●",
    "tested_null": "○",
    "computed": "◆",
    "computed_calibration_only": "◇",
    "untestable": "×",
    "not_covered": "–",
    "wrong_context": "≠",
    "query_failed": "↻",
    "conservation": "▲",
}
FLAGS = {
    "possible_label_circularity": "the ClinVar label may rest on evidence the model also uses",
    "mouse_cell_evidence": "lab evidence comes from mouse cells",
    "distal_prediction": "AlphaGenome predicts over a long distance (distal element or > 50 kb "
    "from the TSS), where it is less reliable",
    "proxy_context_prediction": "AlphaGenome tracks are from a proxy cell type or tissue, not "
    "the disease context",
    "partial_gene_window": "the AlphaGenome window covers only the TSS or part of the target gene",
    "outside_mechanism_scope": "the gene acts through a mechanism the model does not cover",
    "mechanism_unobservable": "the assay that tested this variant cannot observe the gene's "
    "disease mechanism, and neither can AlphaGenome (curated, e.g. the SHH ZRS): the lab result "
    "is left out of the score and no benign points are given",
    "stratum_not_evaluable": "too few labels to calibrate this evidence stratum",
}
LEGEND = {
    "observed": "measured effect in a relevant context",
    "tested_null": "tested in a relevant context, no effect (with the test's power)",
    "computed": "AlphaGenome prediction filling a gap (with match quality)",
    "computed_calibration_only": "AlphaGenome predicted, but lab data exist: calibration only",
    "untestable": "the assay cannot test this variant (e.g. too rare for eQTL)",
    "not_covered": "no dataset covers this position",
    "wrong_context": "tested only in contexts irrelevant to the disease",
    "query_failed": "retrieval failed: retry, never treated as a gap",
    "conservation": "phyloP conservation score",
}
MATCH_ORDER = {"exact": 0, "parent": 1, "proxy": 2, "none": 3}


def lab_icons(availability: pl.DataFrame, measurements: pl.DataFrame) -> pl.DataFrame:
    """keys, modality, state, detail for the lab modalities (detail: power of a null)."""
    power = (
        measurements.filter(
            (pl.col("kind") == "lab") & (pl.col("status") == Status.TESTED_NULL.value)
        )
        .group_by(*KEYS, "modality")
        .agg(power=pl.col("power").max())
    )
    return (
        availability.filter(pl.col("modality").is_in(LAB))
        .join(power, on=[*KEYS, "modality"], how="left")
        .select(
            *KEYS,
            "modality",
            state=pl.when(pl.col("status") == Status.OBSERVED_POSITIVE.value)
            .then(pl.lit("observed"))
            .when(pl.col("status") == Status.TESTED_NULL.value)
            .then(pl.lit("tested_null"))
            .otherwise(pl.col("absence_reason").fill_null(AbsenceReason.NOT_COVERED.value)),
            detail=pl.when(pl.col("power").is_not_null())
            .then(pl.format("power {}", pl.col("power").round(2)))
            .otherwise(pl.lit(None, pl.Utf8)),
        )
    )


def alphagenome_icons(measurements: pl.DataFrame, keys: pl.DataFrame) -> pl.DataFrame:
    """keys, modality, state, detail for the AlphaGenome modalities."""
    ag = measurements.filter((pl.col("kind") == "alphagenome") & ~pl.col("training_only"))
    summary = ag.group_by(*KEYS, "modality").agg(
        used=pl.col("scoring_use").any(),
        parent=pl.col("match_parent").max(),
        proxy=pl.col("match_proxy").max(),
    )
    full = keys.select(KEYS).join(pl.DataFrame({"modality": list(ALPHAGENOME)}), how="cross")
    return full.join(summary, on=[*KEYS, "modality"], how="left").select(
        *KEYS,
        "modality",
        state=pl.when(pl.col("used"))
        .then(pl.lit("computed"))
        .when(pl.col("used").is_not_null())
        .then(pl.lit("computed_calibration_only"))
        .otherwise(pl.lit("not_covered")),
        detail=pl.when(pl.col("used").is_null())
        .then(pl.lit(None, pl.Utf8))
        .when(pl.col("proxy") > 0)
        .then(pl.lit("match proxy"))
        .when(pl.col("parent") > 0)
        .then(pl.lit("match parent"))
        .otherwise(pl.lit("match exact")),
    )


def icons(
    availability: pl.DataFrame, measurements: pl.DataFrame, variants: pl.DataFrame
) -> pl.DataFrame:
    """Long table: keys, modality, state, icon, detail (lab, AlphaGenome and conservation)."""
    conservation = variants.select(
        *KEYS,
        modality=pl.lit("conservation"),
        state=pl.when(pl.col("phylop").is_not_null())
        .then(pl.lit("conservation"))
        .otherwise(pl.lit("not_covered")),
        detail=pl.format("phyloP {}", pl.col("phylop").round(2)),
    )
    table = pl.concat(
        [
            lab_icons(availability, measurements).join(variants.select(KEYS), on=KEYS, how="semi"),
            alphagenome_icons(measurements, variants),
            conservation,
        ],
        how="vertical_relaxed",
    )
    return table.with_columns(icon=pl.col("state").replace_strict(ICONS, default="?"))


def icon_strings(table: pl.DataFrame) -> pl.DataFrame:
    """keys, provenance: one compact line per variant, e.g. 'mpra ● | eqtl × | ...'."""
    return (
        table.sort("modality")
        .group_by(KEYS)
        .agg(
            provenance=pl.concat_str(
                pl.col("modality"), pl.lit(" "), pl.col("icon"), separator=""
            ).str.join(" | ")
        )
    )


def flags(
    variants: pl.DataFrame,
    measurements: pl.DataFrame,
    evidence: pl.DataFrame,
    calibration: pl.DataFrame,
) -> pl.DataFrame:
    """keys, flags (comma-separated warning flags, empty when none)."""
    mouse = (
        evidence.filter(
            (pl.col("species") == "mouse")
            & pl.col("status").is_in([Status.OBSERVED_POSITIVE.value, Status.TESTED_NULL.value])
        )
        .select(KEYS)
        .unique()
        .with_columns(mouse=pl.lit(True))
    )
    # AlphaGenome records that enter the score, and why each may be less reliable
    alphagenome = (
        measurements.filter((pl.col("kind") == "alphagenome") & pl.col("scoring_use"))
        .join(variants.select(*KEYS, "region_class", "tss_distance"), on=KEYS)
        .group_by(KEYS)
        .agg(
            distal=((pl.col("region_class") == "distal") | (pl.col("tss_distance").abs() > 50_000))
            .fill_null(False)
            .any(),
            proxy=(pl.col("match_proxy") > 0).fill_null(False).any(),
            partial=((pl.col("coverage_tss") > 0) | (pl.col("coverage_partial") > 0))
            .fill_null(False)
            .any(),
        )
    )
    table = (
        variants.select(
            *KEYS,
            "in_scope",
            unobservable=pl.col("mechanism_unobservable").fill_null(False)
            if "mechanism_unobservable" in variants.columns
            else pl.lit(False),
            circular=pl.col("is_labelled").fill_null(False)
            & (
                pl.col("cites_mpra").fill_null(False)
                | pl.col("functional_evidence_text").fill_null(False)
                | pl.col("computational_evidence_text").fill_null(False)
            ),
        )
        .join(mouse, on=KEYS, how="left")
        .join(alphagenome, on=KEYS, how="left")
        .join(calibration.select(*KEYS, "strength"), on=KEYS, how="left")
    )
    named = {  # keys as in FLAGS
        "possible_label_circularity": pl.col("circular"),
        "mouse_cell_evidence": pl.col("mouse").fill_null(False),
        "distal_prediction": pl.col("distal").fill_null(False),
        "proxy_context_prediction": pl.col("proxy").fill_null(False),
        "partial_gene_window": pl.col("partial").fill_null(False),
        "outside_mechanism_scope": ~pl.col("in_scope").fill_null(False),
        "mechanism_unobservable": pl.col("unobservable"),
        "stratum_not_evaluable": pl.col("strength") == "not_evaluable",
    }
    return table.select(
        *KEYS,
        flags=pl.concat_str(
            [pl.when(expr).then(pl.lit(name)) for name, expr in named.items()],
            separator=",",
            ignore_nulls=True,
        ).fill_null(""),
    )
