"""The measurement table: one row per present result the Layer 5 model reads.

Columns
-------
variant_key, gene_id, modality, channel, group (the loading / noise unit), kind (lab /
alphagenome), latent (activity / expression / splicing), latent_index (0 / 1 / 2), signed,
tier (1 functional assay, 2 QTL, 3 element-level, 4 AlphaGenome), context_curie, relevance,
relevance_level (0 primary or context-free, 1 secondary, 2 none), effect, se (raw units), y, se_y
(signed normal scores within the group, see ``standardise``), status, power, weight (power for
tested-nulls, else 1),
scoring_use (may enter the variant's own score: lab unless curated as unable to observe the
mechanism; AlphaGenome only where its lab modalities are a gap, or always with
``gap_rule: off``, see ``gap_rule.py``), training_only, and the AlphaGenome reliability
covariates (COVARIATES; zero for lab rows).
"""

from __future__ import annotations

from typing import Literal

import numpy as np
import polars as pl

from regvar.config import MeasurementConfig
from regvar.l2_gaps.gaps import Purpose
from regvar.l4_measurement.power import detection_power
from regvar.schema import MODALITIES, REGULATORY_CLASSES, Latent, RegionClass, Status

KEYS = ["variant_key", "gene_id"]
PRESENT = [Status.OBSERVED_POSITIVE.value, Status.TESTED_NULL.value]
LATENT_INDEX = {Latent.ACTIVITY.value: 0, Latent.EXPRESSION.value: 1, Latent.SPLICING.value: 2}
LAB_TIER = {"mpra": 1, "mpra_utr": 1, "splicing_assay": 1, "eqtl": 2, "sqtl": 2, "crispr": 3}
ALPHAGENOME_TIER = 4
RELEVANCE_LEVEL = {"primary": 0, "not_applicable": 0, "secondary": 1, "none": 2}
TRAINING = "training"

REGION_DUMMIES = tuple(
    sorted(r.value for r in REGULATORY_CLASSES if r is not RegionClass.PROMOTER)
)  # promoter is the reference level
COVARIATES = (
    "log_distance_kb",
    "log_offset_kb",
    "match_parent",
    "match_proxy",
    "imputed",
    "coverage_tss",
    "coverage_partial",
    *(f"region_{r}" for r in REGION_DUMMIES),
)
# The spread of a prediction across tracks is not a covariate: it grows with the size of the
# effect itself (rank correlation 0.6-0.9), so as a noise term it lets the model call every large
# prediction noise (seen in v1: CAGE and RNA-seq loadings ~0). It stays in the record's extra.
AG_EXTRA = pl.Struct(
    {
        "condition": pl.Utf8,
        "role": pl.Utf8,
        "imputation": pl.Utf8,
        "n_tracks": pl.Int64,
        "track_sd": pl.Float64,
        "window_start": pl.Int64,
        "gene_coverage": pl.Utf8,
        "variant_offset": pl.Int64,
        "signed": pl.Boolean,
    }
)


def _relevance_level() -> pl.Expr:
    return pl.col("relevance").replace_strict(RELEVANCE_LEVEL, default=2, return_dtype=pl.Int64)


def lab_measurements(evidence: pl.DataFrame, config: MeasurementConfig) -> pl.DataFrame:
    """Present lab results of modalities the stage-1 model measures.

    ``evidence`` is Layer 2's evidence_relevance table (records plus ``relevance``).
    """
    stage1 = [name for name in LAB_TIER if MODALITIES[name].latent.value in LATENT_INDEX]
    lab = evidence.filter(pl.col("modality").is_in(stage1) & pl.col("status").is_in(PRESENT))
    power = np.ones(lab.height)
    for modality in lab["modality"].unique().to_list():
        rows = (lab["modality"] == modality).to_numpy()
        if modality in config.min_effect and modality in config.power_alpha:
            power[rows] = detection_power(
                config.min_effect[modality],
                lab.filter(pl.col("modality") == modality)["se"].fill_null(np.nan).to_numpy(),
                config.power_alpha[modality],
            )
    lab = lab.with_columns(power=pl.Series(power).fill_nan(None).fill_null(1.0))
    return lab.select(
        *KEYS,
        "modality",
        "channel",
        group="modality",
        kind=pl.lit("lab"),
        latent=pl.col("modality").replace_strict({m: MODALITIES[m].latent.value for m in stage1}),
        signed=pl.col("modality").replace_strict({m: MODALITIES[m].directional for m in stage1}),
        tier=pl.col("modality").replace_strict(LAB_TIER, return_dtype=pl.Int64),
        context_curie="context_curie",
        relevance=pl.col("relevance").fill_null("not_applicable"),
        effect="effect",
        se="se",
        status="status",
        power="power",
        weight=pl.when(pl.col("status") == Status.TESTED_NULL.value)
        .then(pl.col("power"))
        .otherwise(pl.lit(1.0)),
        scoring_use=pl.lit(True),
    )


def alphagenome_measurements(
    evidence: pl.DataFrame,
    queues: pl.DataFrame,
    variants: pl.DataFrame,
    gap_rule: Literal["strict", "off"] = "strict",
    extra_gaps: pl.DataFrame | None = None,
) -> pl.DataFrame:
    """Present AlphaGenome predictions with their reliability covariates.

    ``queues`` (Layer 2) says per variant and AlphaGenome modality whether the prediction fills a
    gap; variants without a queue row are stage-1 training variants. ``variants`` supplies
    region_class and tss_distance. ``gap_rule`` (see ``gap_rule.py``): ``strict`` scores only gap
    rows (plus ``extra_gaps``: variant_key, gene_id, modality), ``off`` every queued row.
    """
    present = evidence.filter(pl.col("status") == Status.OBSERVED_POSITIVE.value).with_columns(
        info=pl.col("extra").str.json_decode(AG_EXTRA)
    )
    purpose = queues.select(*KEYS, modality="alphagenome_modality", purpose="purpose")
    if extra_gaps is not None and extra_gaps.height:
        promoted = extra_gaps.select(*KEYS, "modality").with_columns(promoted=pl.lit(True))
        purpose = (
            purpose.join(promoted, on=[*KEYS, "modality"], how="left")
            .with_columns(
                purpose=pl.when(pl.col("promoted").fill_null(False))
                .then(pl.lit(Purpose.GAP))
                .otherwise(pl.col("purpose"))
            )
            .drop("promoted")
        )
    located = (
        present.join(purpose, on=[*KEYS, "modality"], how="left")
        .join(variants.select(*KEYS, "region_class", "tss_distance"), on=KEYS, how="left")
        .with_columns(purpose=pl.col("purpose").fill_null(TRAINING))
    )
    # a variant with no queue row is a training variant (or had a failed lab query: a retry,
    # never a gap), so it is not scored under either rule
    scored = (
        pl.col("purpose") == Purpose.GAP if gap_rule == "strict" else pl.col("purpose") != TRAINING
    )
    info = pl.col("info")
    covariates = {
        "log_distance_kb": (pl.col("tss_distance").abs().fill_null(0) / 1000 + 1).log10(),
        "log_offset_kb": (
            info.struct.field("variant_offset").abs().fill_null(0) / 1000 + 1
        ).log10(),
        "match_parent": (pl.col("match_quality") == "parent").cast(pl.Float64),
        "match_proxy": (pl.col("match_quality") == "proxy").cast(pl.Float64),
        "imputed": (info.struct.field("imputation") != "observed").cast(pl.Float64),
        "coverage_tss": (info.struct.field("gene_coverage") == "tss").cast(pl.Float64),
        "coverage_partial": (info.struct.field("gene_coverage") == "partial_gene").cast(pl.Float64),
        **{f"region_{r}": (pl.col("region_class") == r).cast(pl.Float64) for r in REGION_DUMMIES},
    }
    return located.select(
        *KEYS,
        "modality",
        "channel",
        group=pl.concat_str("modality", pl.lit(":"), "channel"),
        kind=pl.lit("alphagenome"),
        latent=pl.col("modality").replace_strict(
            {m: s.latent.value for m, s in MODALITIES.items() if m.startswith("alphagenome_")}
        ),
        signed=info.struct.field("signed").fill_null(False),
        tier=pl.lit(ALPHAGENOME_TIER, dtype=pl.Int64),
        context_curie="context_curie",
        relevance=pl.col("relevance").fill_null("not_applicable"),
        effect="effect",
        se=pl.lit(None, dtype=pl.Float64),
        status="status",
        power=pl.lit(1.0),
        weight=pl.lit(1.0),
        scoring_use=scored,
        **{name: expr.cast(pl.Float64) for name, expr in covariates.items()},
    )


SCORE_KNOTS = 400  # quantile knots of the smooth |effect| -> score map used for standard errors
MIN_DISTINCT = 20  # fewer distinct non-zero |effect| values: a rank scale is meaningless


def normal_scores(effect: np.ndarray, se: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Signed normal scores: y = sign(effect) * Phi^-1(0.5 + 0.5 * F(|effect|)), F the empirical
    CDF of |effect| (average ranks). Zero stays zero and the order of |effect| is kept; a signed
    channel becomes ~N(0, 1), an unsigned one ~half-normal. Standard errors are carried through
    the local slope of the map (piecewise linear between quantile knots of |effect|).
    """
    from scipy.special import ndtri
    from scipy.stats import rankdata

    a = np.abs(effect)
    n = len(a)
    y = np.sign(effect) * ndtri(0.5 + 0.5 * (rankdata(a) - 0.5) / n)
    probs = np.clip(np.linspace(0.0, 1.0, SCORE_KNOTS + 1), 0.5 / n, 1 - 0.5 / n)
    knots = np.concatenate([[0.0], np.quantile(a, probs)])
    scores = np.concatenate([[0.0], ndtri(0.5 + 0.5 * probs)])
    knots, first = np.unique(knots, return_index=True)
    scores = scores[first]
    slope = np.diff(scores) / np.diff(knots)
    segment = np.clip(np.searchsorted(knots, a, side="right") - 1, 0, len(slope) - 1)
    return y, se * slope[segment]


def standardise(measurements: pl.DataFrame, min_scale: float) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Put every channel group on one scale by rank (``normal_scores``).

    Raw scales differ by channel and are extremely heavy-tailed (AlphaGenome kurtosis 60-1,150:
    most effects ~0, a few huge). Divided by a root-mean-square they stay heavy-tailed, and the
    stage-1 model then spends the relevance mixture on the shape of each channel instead of on
    the agreement between channels. Groups with fewer than ``MIN_DISTINCT`` distinct non-zero
    effects (e.g. SpliceVarDB's 0 / 0.5 / 1 coding) are divided by their root-mean-square effect.
    Returns (measurements with y / se_y, scales: group, n, method, rms, median_abs).
    """
    parts, rows = [], []
    for (group,), part in measurements.group_by("group", maintain_order=True):
        effect = part["effect"].to_numpy().astype(np.float64)
        se = part["se"].fill_null(0.0).to_numpy().astype(np.float64)
        rms = max(float(np.sqrt(np.mean(effect**2))), min_scale)
        distinct = np.unique(np.abs(effect[effect != 0])).size
        if distinct >= MIN_DISTINCT:
            y, se_y = normal_scores(effect, se)
            method = "rank"
        else:
            y, se_y, method = effect / rms, se / rms, "rms"
        parts.append(part.with_columns(y=pl.Series(y), se_y=pl.Series(se_y)))
        rows.append((group, part.height, method, rms, float(np.median(np.abs(effect)))))
    scales = pl.DataFrame(
        rows, schema=["group", "n", "method", "rms", "median_abs"], orient="row"
    ).sort("group")
    return pl.concat(parts), scales


def build(
    lab: pl.DataFrame,
    alphagenome: pl.DataFrame,
    training_keys: pl.DataFrame,
    min_scale: float,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Combine lab and AlphaGenome rows, mark training-only variants, add levels and scale.

    Training variants (``training_keys``: variant_key, gene_id) have no disease context: their
    measured cell lines are the reference context, so every record counts as primary, and they
    never enter a score.
    """
    zero = {name: pl.lit(0.0) for name in COVARIATES}
    combined = pl.concat(
        [lab.with_columns(**zero), alphagenome.select(*lab.columns, *COVARIATES)],
        how="vertical_relaxed",
    ).filter(pl.col("effect").is_not_null() & pl.col("effect").is_finite())
    training = training_keys.select(KEYS).unique().with_columns(training_only=pl.lit(True))
    combined = (
        combined.join(training, on=KEYS, how="left")
        .with_columns(pl.col("training_only").fill_null(False))
        .with_columns(
            relevance=pl.when(pl.col("training_only"))
            .then(pl.lit("primary"))
            .otherwise(pl.col("relevance")),
            scoring_use=pl.col("scoring_use") & ~pl.col("training_only"),
        )
        .with_columns(
            relevance_level=_relevance_level(),
            latent_index=pl.col("latent").replace_strict(LATENT_INDEX, return_dtype=pl.Int64),
        )
    )
    return standardise(combined, min_scale)
