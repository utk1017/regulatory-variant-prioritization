"""Discrimination and calibration metrics, with bootstrap confidence intervals, per group."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import polars as pl
from numpy.typing import NDArray
from sklearn.metrics import average_precision_score, roc_auc_score

KEYS = ["variant_key", "gene_id"]
GROUPS = ("rich", "sparse", "in_scope", "out_of_scope")

Metric = Callable[[NDArray[np.bool_], NDArray[np.float64]], float]


def evaluation_group() -> pl.Expr:
    """rich / sparse for in-scope genes; out_of_scope otherwise."""
    return (
        pl.when(pl.col("in_scope").fill_null(False))
        .then(pl.col("stratum"))
        .otherwise(pl.lit("out_of_scope"))
    )


def bootstrap_ci(
    y: NDArray[np.bool_],
    score: NDArray[np.float64],
    metric: Metric,
    n: int,
    seed: int,
) -> tuple[float | None, float | None]:
    """Percentile 95% interval over resamples that contain both classes."""
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(n):
        idx = rng.integers(0, len(y), len(y))
        if 0 < y[idx].sum() < len(idx):
            values.append(metric(y[idx], score[idx]))
    if not values:
        return None, None
    return float(np.quantile(values, 0.025)), float(np.quantile(values, 0.975))


def brier(y: NDArray[np.bool_], probability: NDArray[np.float64]) -> float:
    return float(np.mean((probability - y.astype(float)) ** 2))


def reliability(y: NDArray[np.bool_], probability: NDArray[np.float64], bins: int) -> pl.DataFrame:
    """Mean predicted vs observed frequency in equal-width probability bins."""
    edges = np.linspace(0, 1, bins + 1)
    which = np.clip(np.digitize(probability, edges[1:-1]), 0, bins - 1)
    rows = [
        (
            b,
            float(probability[which == b].mean()),
            float(y[which == b].mean()),
            int((which == b).sum()),
        )
        for b in range(bins)
        if (which == b).any()
    ]
    return pl.DataFrame(
        rows,
        schema={
            "bin": pl.Int64,
            "mean_predicted": pl.Float64,
            "observed": pl.Float64,
            "n": pl.Int64,
        },
        orient="row",
    )


def score_metrics(
    frame: pl.DataFrame,
    method: str,
    n_bootstraps: int,
    seed: int,
    probability: str | None = None,
) -> pl.DataFrame:
    """Metrics of ``score`` (and Brier of ``probability``) per evaluation group.

    ``frame``: labelled variants with label, score, group (and the probability column).
    Missing scores are dropped and counted (``n_missing``): a baseline that cannot score a
    variant is not rewarded for it.
    """
    rows = []
    for group in GROUPS:
        part = frame.filter(
            pl.col("group").is_in(["rich", "sparse"])
            if group == "in_scope"
            else pl.col("group") == group
        )
        scored = part.filter(pl.col("score").is_not_null() & pl.col("score").is_finite())
        y = (scored["label"] == "pathogenic").to_numpy()
        score = scored["score"].to_numpy().astype(float)
        row: dict[str, object] = {
            "method": method,
            "group": group,
            "n_pathogenic": int(y.sum()),
            "n_benign": int((~y).sum()),
            "n_missing": part.height - scored.height,
        }
        if 0 < y.sum() < len(y):
            auroc: Metric = lambda a, b: float(roc_auc_score(a, b))  # noqa: E731
            auprc: Metric = lambda a, b: float(average_precision_score(a, b))  # noqa: E731
            row["auroc"] = auroc(y, score)
            row["auroc_lo"], row["auroc_hi"] = bootstrap_ci(y, score, auroc, n_bootstraps, seed)
            row["auprc"] = auprc(y, score)
            row["auprc_lo"], row["auprc_hi"] = bootstrap_ci(y, score, auprc, n_bootstraps, seed + 1)
            row["prevalence"] = float(y.mean())
        if probability is not None and len(y) > 0:
            p = scored[probability].to_numpy().astype(float)
            finite = np.isfinite(p)
            if finite.any():
                row["brier"] = brier(y[finite], p[finite])
        rows.append(row)
    return pl.DataFrame(rows, infer_schema_length=None)
