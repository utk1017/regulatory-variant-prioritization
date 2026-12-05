"""Baseline scores: points, conservation, AlphaGenome alone, regularised logistic regression,
LightGBM with missingness visible vs hidden, and external scores (CADD, regBase, AVI).

The learned baselines see the same evidence as regvar, flattened into one row per variant, and
are scored leave-one-gene-out like regvar. LightGBM with missingness *visible* can learn "has an
eQTL result = common = benign".

Hiding missingness (untested = 0) does not stop that shortcut: real measurements are never
exactly 0, so a tree still sees who was tested. Hence three more (v1.1):
- ``logistic_no_lab`` / ``lightgbm_no_lab``: the same models without lab columns (AlphaGenome,
  conservation, region and gene features). These are the fair flexible comparators.
- ``lightgbm_tested_only``: each lab column replaced by a flag, 1 if that lab tested the variant.
  It knows who was tested and nothing that was measured. If it scores like ``lightgbm_hidden``,
  the lab columns help only through testing status. (Shuffling the values among tested variants
  is a noisier version of the same control: its result varies with the shuffle.)
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import numpy as np
import polars as pl
from numpy.typing import NDArray

from regvar.l5_model.points import disease_direction

KEYS = ["variant_key", "gene_id"]
LAB_GROUPS = ("mpra", "mpra_utr", "eqtl", "sqtl", "splicing_assay")
REGIONS = ("promoter", "utr5", "utr3", "intron_proximal", "intron_deep", "distal")
EXTERNAL = ("cadd", "regbase", "avi")

# learned baseline -> (model, missingness visible, lab evidence: "values" | "none" | "tested")
LEARNED: dict[str, tuple[str, bool, str]] = {
    "logistic": ("logistic", False, "values"),
    "lightgbm_visible": ("lightgbm", True, "values"),
    "lightgbm_hidden": ("lightgbm", False, "values"),
    "logistic_no_lab": ("logistic", False, "none"),
    "lightgbm_no_lab": ("lightgbm", False, "none"),
    "lightgbm_tested_only": ("lightgbm", False, "tested"),
}


def evidence_features(measurements: pl.DataFrame, variants: pl.DataFrame) -> pl.DataFrame:
    """Per variant and evidence group: the largest effect in the disease direction (NaN if none).

    All non-training records are used (baselines are not bound by the gap rule). Signed effects
    count in the gene's disease direction; unsigned ones and unknown mechanisms by magnitude.
    """
    oriented = (
        measurements.filter(~pl.col("training_only"))
        .join(variants.select(*KEYS, direction=disease_direction()), on=KEYS)
        .with_columns(
            value=pl.when(pl.col("signed") & (pl.col("direction") != 0))
            .then(pl.col("y") * pl.col("direction"))
            .otherwise(pl.col("y").abs()),
            column=pl.concat_str(pl.lit("x_"), pl.col("group").str.replace_all(":", "_")),
        )
    )
    wide = (
        oriented.group_by(*KEYS, "column")
        .agg(pl.col("value").max())
        .pivot(on="column", index=KEYS, values="value")
    )
    # sorted columns: group_by order varies between runs, and LightGBM breaks ties by column
    wide = wide.select(*KEYS, *sorted(c for c in wide.columns if c not in KEYS))
    return variants.select(KEYS).join(wide, on=KEYS, how="left")


def lab_columns(evidence: pl.DataFrame) -> list[str]:
    """Evidence columns that hold lab results (everything but AlphaGenome)."""
    return [c for c in evidence.columns if c.startswith("x_") and not c.startswith("x_alphagenome")]


def without_lab(evidence: pl.DataFrame) -> pl.DataFrame:
    return evidence.drop(lab_columns(evidence))


def tested_only(evidence: pl.DataFrame) -> pl.DataFrame:
    """Each lab column as a flag: 1 where that lab tested the variant, missing elsewhere."""
    return evidence.with_columns(
        pl.when(pl.col(c).is_not_null()).then(1.0).otherwise(None).alias(c)
        for c in lab_columns(evidence)
    )


def feature_matrix(
    variants: pl.DataFrame, evidence: pl.DataFrame, *, visible_missingness: bool
) -> tuple[pl.DataFrame, list[str]]:
    """Keys + numeric features. Hidden missingness: NaN -> 0 and no indicators."""
    table = variants.select(
        *KEYS,
        "phylop",
        **{f"region_{r}": pl.col("region_class") == r for r in REGIONS},
        **{
            f"mechanism_{m}": pl.col("mechanism") == m
            for m in ("loss_of_function", "gain_of_function", "unknown")
        },
        **{f"inheritance_{m}": pl.col("inheritance") == m for m in ("AD", "AR", "SD", "XL")},
        phaplo=pl.col("phaplo").cast(pl.Float64),
        ptriplo=pl.col("ptriplo").cast(pl.Float64),
        loeuf=pl.col("loeuf").cast(pl.Float64),
    ).join(evidence, on=KEYS, how="left")
    names = [c for c in table.columns if c not in KEYS]
    table = table.with_columns(pl.col(c).cast(pl.Float64) for c in names)
    measured = [c for c in names if c.startswith("x_")]
    if visible_missingness:
        table = table.with_columns(
            pl.col(c).is_null().cast(pl.Float64).alias(f"missing_{c}") for c in measured
        )
    else:
        table = table.with_columns(pl.col(c).fill_null(0.0) for c in names)
    return table, [c for c in table.columns if c not in KEYS]


Model = Callable[[NDArray[np.float64], NDArray[np.bool_], NDArray[np.float64]], NDArray[np.float64]]


def logistic_model(
    x: NDArray[np.float64], y: NDArray[np.bool_], new: NDArray[np.float64]
) -> NDArray[np.float64]:
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    model = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=5000))
    model.fit(np.nan_to_num(x, nan=0.0), y)
    probability = np.asarray(model.predict_proba(np.nan_to_num(new, nan=0.0)), dtype=np.float64)
    return probability[:, 1]


def lightgbm_model(
    x: NDArray[np.float64], y: NDArray[np.bool_], new: NDArray[np.float64]
) -> NDArray[np.float64]:
    from lightgbm import LGBMClassifier

    model = LGBMClassifier(
        n_estimators=300, learning_rate=0.05, num_leaves=15, min_child_samples=10, verbose=-1
    )
    model.fit(x, y)
    probability = np.asarray(model.predict_proba(new), dtype=np.float64)
    return probability[:, 1]


def leave_one_gene_out(
    variants: pl.DataFrame, features: pl.DataFrame, names: list[str], model: Model
) -> pl.DataFrame:
    """Probabilities for every variant from a model that never saw its gene's labels."""
    table = variants.select(*KEYS, "label", "is_labelled", "in_scope").join(features, on=KEYS)
    train = table.filter(
        pl.col("is_labelled").fill_null(False) & pl.col("in_scope").fill_null(False)
    )
    genes = sorted(train["gene_id"].unique().to_list())

    def run(train_rows: pl.DataFrame, rows: pl.DataFrame) -> NDArray[np.float64]:
        y = (train_rows["label"] == "pathogenic").to_numpy()
        if y.all() or not y.any():
            return np.full(rows.height, float(y.mean()))
        return model(train_rows.select(names).to_numpy(), y, rows.select(names).to_numpy())

    parts = []
    for gene in genes:
        rows = table.filter(pl.col("gene_id") == gene)
        parts.append(
            rows.select(KEYS).with_columns(
                score=pl.Series(run(train.filter(pl.col("gene_id") != gene), rows))
            )
        )
    rest = table.filter(~pl.col("gene_id").is_in(genes))
    if rest.height:
        parts.append(rest.select(KEYS).with_columns(score=pl.Series(run(train, rest))))
    return pl.concat(parts)


def alphagenome_alone(evidence: pl.DataFrame) -> pl.DataFrame:
    """Largest disease-direction AlphaGenome effect over all its channels."""
    columns = [c for c in evidence.columns if c.startswith("x_alphagenome")]
    if not columns:
        return evidence.select(KEYS).with_columns(score=pl.lit(None, pl.Float64))
    return evidence.select(*KEYS, score=pl.max_horizontal(columns))


def external(regional_dir: Path, name: str, variants: pl.DataFrame) -> pl.DataFrame | None:
    """A fetched external score keyed by variant (None when not fetched)."""
    path = regional_dir / f"{name}.parquet"
    if not path.exists():
        return None
    scores = pl.read_parquet(path).unique("variant_key")
    return variants.select(KEYS).join(
        scores.select("variant_key", "score"), on="variant_key", how="left"
    )


def baseline_scores(
    names: tuple[str, ...],
    variants: pl.DataFrame,
    measurements: pl.DataFrame,
    points: pl.DataFrame,
    regional_dir: Path,
) -> tuple[dict[str, pl.DataFrame], list[str]]:
    """Scores per baseline (keys, score[, probability]) and notes on skipped baselines."""
    evidence = evidence_features(measurements, variants)
    out: dict[str, pl.DataFrame] = {}
    notes: list[str] = []
    for name in names:
        if name == "points":
            out[name] = points.select(*KEYS, score=pl.col("points_total").cast(pl.Float64))
        elif name == "conservation":
            out[name] = variants.select(*KEYS, score="phylop")
        elif name == "alphagenome":
            out[name] = alphagenome_alone(evidence)
        elif name in LEARNED:
            kind, visible, lab = LEARNED[name]
            seen = {
                "values": lambda: evidence,
                "none": lambda: without_lab(evidence),
                "tested": lambda: tested_only(evidence),
            }[lab]()
            features, columns = feature_matrix(variants, seen, visible_missingness=visible)
            model = logistic_model if kind == "logistic" else lightgbm_model
            scored = leave_one_gene_out(variants, features, columns, model)
            out[name] = scored.with_columns(probability=pl.col("score"))
        elif name in EXTERNAL:
            table = external(regional_dir, name, variants)
            if table is None:
                notes.append(f"{name}: not fetched (`regvar fetch-regions {name}`); skipped")
            else:
                out[name] = table
        else:
            raise ValueError(f"unknown baseline {name!r}")
    return out, notes
