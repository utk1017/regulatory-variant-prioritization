"""Masking experiment: on evidence-rich variants, hide all lab evidence and let AlphaGenome fill in.

Same variants, same fitted model, same calibration: only the evidence changes. Comparing masked
with unmasked scores, points and discrimination measures what AlphaGenome completion recovers.
Stage-1 parameters are cross-fitted by gene, so AlphaGenome's reliability for a variant was never
learned from that variant's own element.
"""

from __future__ import annotations

import numpy as np
import polars as pl
from sklearn.metrics import roc_auc_score

from regvar.config import CalibrationConfig, ModelConfig
from regvar.l5_model.pipeline import ModelArtifacts, rescore
from regvar.l6_calibration import excalibr_adapter
from regvar.l6_calibration.calibrate import StratumResult, ThresholdFn, assign

KEYS = ["variant_key", "gene_id"]


def masked_records(measurements: pl.DataFrame, variants: pl.DataFrame) -> pl.DataFrame:
    """No lab records; every AlphaGenome record counts, as if each lab modality were a gap."""
    return (
        measurements.join(variants.select(KEYS), on=KEYS, how="semi")
        .filter((pl.col("kind") == "alphagenome") & ~pl.col("training_only"))
        .with_columns(scoring_use=pl.lit(True))
    )


def run_masking(
    measurements: pl.DataFrame,
    variants: pl.DataFrame,
    scores: pl.DataFrame,
    artifacts: ModelArtifacts,
    rich: StratumResult,
    model_config: ModelConfig,
    calibration: CalibrationConfig,
    seed: int,
    threshold_fn: ThresholdFn = excalibr_adapter.tier_thresholds,
) -> tuple[pl.DataFrame, dict[str, object]]:
    """Per-variant masked vs unmasked results for in-scope evidence-rich variants, and a summary."""
    targets = variants.filter(pl.col("in_scope").fill_null(False) & (pl.col("stratum") == "rich"))
    if targets.is_empty():
        return pl.DataFrame(), {"note": "no evidence-rich variants"}
    masked, _ = rescore(
        masked_records(measurements, targets), targets, artifacts, model_config, seed
    )
    flag = ["mechanism_unobservable"] if "mechanism_unobservable" in targets.columns else []
    table = (
        targets.select(*KEYS, "label", *flag)
        .join(scores.select(*KEYS, score="score"), on=KEYS)
        .join(masked.select(*KEYS, score_masked="score"), on=KEYS)
    )
    blind = table["mechanism_unobservable"] if flag else None
    unmasked_cal = assign(
        rich, table["score"].to_numpy(), calibration, threshold_fn, unobservable=blind
    )
    masked_cal = assign(
        rich, table["score_masked"].to_numpy(), calibration, threshold_fn, unobservable=blind
    )
    table = table.with_columns(
        points=unmasked_cal["points"],
        points_masked=masked_cal["points"],
        posterior=unmasked_cal["posterior"],
        posterior_masked=masked_cal["posterior"],
    ).drop(flag)
    labelled = table.filter(pl.col("label").is_in(["pathogenic", "benign"]))
    y = (labelled["label"] == "pathogenic").to_numpy()
    summary: dict[str, object] = {
        "variants": table.height,
        "labelled": labelled.height,
        "mean_abs_score_change": float(
            np.mean(np.abs(table["score"].to_numpy() - table["score_masked"].to_numpy()))
        ),
        "score_correlation": float(np.corrcoef(table["score"], table["score_masked"])[0, 1])
        if table.height > 2
        else None,
    }
    if rich.evaluable:
        same = table["points"].to_numpy() == table["points_masked"].to_numpy()
        summary["points_agreement"] = float(np.mean(same))
    if 0 < y.sum() < len(y):
        summary["auroc_unmasked"] = float(roc_auc_score(y, labelled["score"]))
        summary["auroc_masked"] = float(roc_auc_score(y, labelled["score_masked"]))
    return table, summary
