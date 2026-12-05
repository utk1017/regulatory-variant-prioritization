"""Evidence ledger: how many ACMG points each evidence source contributes to a variant.

Each modality the variant's score used is left out in turn (and conservation set to its
training mean); the variant is re-scored with the same fitted model and calibration, and the
change in points is that modality's contribution. The measured share is the part of the total
contribution that comes from lab evidence rather than computation (AlphaGenome, conservation).
"""

from __future__ import annotations

import numpy as np
import polars as pl

from regvar.config import CalibrationConfig, ModelConfig
from regvar.l5_model.pipeline import ModelArtifacts, rescore
from regvar.l6_calibration.calibrate import StratumResult, assign

KEYS = ["variant_key", "gene_id"]
CONSERVATION = "conservation"


def _points(
    scores: pl.DataFrame,
    variants: pl.DataFrame,
    results: dict[str, StratumResult],
    config: CalibrationConfig,
) -> pl.DataFrame:
    flag = ["mechanism_unobservable"] if "mechanism_unobservable" in variants.columns else []
    table = scores.join(variants.select(*KEYS, "stratum", "in_scope", *flag), on=KEYS)
    parts = []
    for (stratum,), rows in table.group_by("stratum", maintain_order=True):
        result = results.get(str(stratum))
        if result is None or not rows["in_scope"].fill_null(False).any():
            continue
        assigned = assign(
            result,
            rows["score"].to_numpy(),
            config,
            unobservable=rows["mechanism_unobservable"] if flag else None,
        )
        parts.append(rows.select(KEYS).with_columns(points=assigned["points"]))
    return (
        pl.concat(parts)
        if parts
        else pl.DataFrame(schema={**dict.fromkeys(KEYS, pl.Utf8), "points": pl.Int64})
    )


def evidence_ledger(
    measurements: pl.DataFrame,
    variants: pl.DataFrame,
    calibrated: pl.DataFrame,
    artifacts: ModelArtifacts,
    results: dict[str, StratumResult],
    model: ModelConfig,
    calibration: CalibrationConfig,
    seed: int,
) -> pl.DataFrame:
    """Long table: keys, modality, kind (lab / computed), points_without, delta_points.

    ``calibrated``: Layer 6 points for these variants (the full-evidence baseline). With a
    ``mechanism_unobservable`` column in ``variants``, rescored points follow Layer 6's rule for
    those variants (no benign points).
    """
    variants = variants.filter(pl.col("in_scope").fill_null(False))
    records = measurements.filter(pl.col("scoring_use") & ~pl.col("training_only")).join(
        variants.select(KEYS), on=KEYS, how="semi"
    )
    base = calibrated.select(*KEYS, points_full="points")
    parts = []
    for modality in sorted(records["modality"].unique().to_list()):
        users = records.filter(pl.col("modality") == modality).select(KEYS).unique()
        subset = variants.join(users, on=KEYS, how="semi")
        without, _ = rescore(
            records.filter(pl.col("modality") != modality), subset, artifacts, model, seed
        )
        kind = "lab" if not modality.startswith("alphagenome_") else "computed"
        parts.append(
            _points(without, subset, results, calibration).with_columns(
                modality=pl.lit(modality), kind=pl.lit(kind)
            )
        )
    no_conservation = variants.filter(pl.col("phylop").is_not_null()).with_columns(
        phylop=pl.lit(artifacts.conservation.mean)
    )
    if no_conservation.height:
        without, _ = rescore(records, no_conservation, artifacts, model, seed)
        parts.append(
            _points(without, no_conservation, results, calibration).with_columns(
                modality=pl.lit(CONSERVATION), kind=pl.lit("computed")
            )
        )
    if not parts:
        return pl.DataFrame()
    return (
        pl.concat(parts)
        .rename({"points": "points_without"})
        .join(base, on=KEYS, how="left")
        .with_columns(delta_points=pl.col("points_full") - pl.col("points_without"))
        .drop("points_full")
    )


def measured_share(ledger: pl.DataFrame) -> pl.DataFrame:
    """keys, measured_share: lab share of the absolute point contributions (null if none)."""
    if ledger.is_empty():
        return pl.DataFrame(schema={**dict.fromkeys(KEYS, pl.Utf8), "measured_share": pl.Float64})
    return ledger.group_by(KEYS).agg(
        measured_share=(
            pl.when(pl.col("kind") == "lab").then(pl.col("delta_points").abs()).otherwise(0).sum()
            / pl.col("delta_points").abs().sum()
        ).fill_nan(None)
    )


def top_k_probability(draws: np.ndarray, ks: tuple[int, ...]) -> dict[int, np.ndarray]:
    """P(variant in the top k) over posterior draws: ``draws`` is (n variants, n draws)."""
    if draws.size == 0:
        return {k: np.zeros(0) for k in ks}
    order = np.argsort(-draws, axis=0)
    ranks = np.empty_like(order)
    columns = np.arange(draws.shape[1])
    ranks[order, columns] = np.arange(draws.shape[0])[:, None]
    return {k: (ranks < k).mean(axis=1) for k in ks}
