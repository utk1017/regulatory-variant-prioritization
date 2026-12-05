from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from regvar.config import CalibrationConfig, RunConfig, load_run_config
from regvar.evaluation import baselines, experiments, refits
from regvar.evaluation.metrics import reliability, score_metrics
from regvar.l6_calibration.mixture import MixtureFit
from regvar.l6_calibration.run import calibrate_all
from tests import synthetic


def test_metrics_per_group_count_unscored_variants() -> None:
    frame = pl.DataFrame(
        {
            "label": ["pathogenic", "pathogenic", "benign", "benign", "benign", "pathogenic"],
            "score": [0.9, 0.8, 0.1, 0.2, None, 0.7],
            "probability": [0.9, 0.8, 0.1, 0.2, 0.5, 0.7],
            "group": ["rich", "rich", "rich", "rich", "rich", "out_of_scope"],
        }
    )
    table = score_metrics(frame, "m", n_bootstraps=50, seed=0, probability="probability")
    rich = table.filter(pl.col("group") == "rich").row(0, named=True)
    assert rich["auroc"] == 1.0 and rich["n_missing"] == 1
    assert rich["brier"] == pytest.approx(np.mean([0.01, 0.04, 0.01, 0.04]))
    in_scope = table.filter(pl.col("group") == "in_scope").row(0, named=True)
    assert in_scope["n_pathogenic"] == 2  # out_of_scope excluded
    assert table.filter(pl.col("group") == "out_of_scope")["auroc"].to_list() == [None]


def test_reliability_bins_compare_prediction_and_outcome() -> None:
    curve = reliability(np.array([True, False, True, True]), np.array([0.05, 0.05, 0.95, 0.95]), 10)
    assert curve.select("bin", "observed").rows() == [(0, 0.5), (9, 1.0)]


def test_evidence_features_orient_to_the_disease_direction() -> None:
    measurements, variants = synthetic.panel(n_per_gene=4)
    features = baselines.evidence_features(measurements, variants)
    lab = measurements.filter(pl.col("modality") == "mpra_utr").join(
        variants.select("variant_key", "mechanism"), on="variant_key"
    )
    merged = lab.join(features, on=["variant_key", "gene_id"])
    for mechanism, y, x in merged.select("mechanism", "y", "x_mpra_utr").rows():
        expected = {"loss_of_function": -y, "gain_of_function": y, "unknown": abs(y)}[mechanism]
        assert x == pytest.approx(expected)


def test_missingness_is_visible_or_hidden() -> None:
    measurements, variants = synthetic.panel(n_per_gene=4)
    evidence = baselines.evidence_features(measurements, variants)
    visible, names_v = baselines.feature_matrix(variants, evidence, visible_missingness=True)
    hidden, names_h = baselines.feature_matrix(variants, evidence, visible_missingness=False)
    assert "missing_x_mpra_utr" in names_v and "missing_x_mpra_utr" not in names_h
    assert hidden.select(names_h).null_count().sum_horizontal().item() == 0
    assert visible["x_mpra_utr"].null_count() > 0


def test_learned_baselines_score_out_of_gene() -> None:
    measurements, variants = synthetic.panel()
    scored, _ = baselines.baseline_scores(
        ("logistic", "lightgbm_hidden", "points", "alphagenome", "conservation", "cadd"),
        variants,
        measurements,
        variants.select("variant_key", "gene_id").with_columns(points_total=pl.lit(1)),
        regional_dir=synthetic.Path("/nonexistent"),
    )
    assert "cadd" not in scored  # not fetched: skipped, not faked
    logistic = scored["logistic"]
    assert logistic.height == variants.height
    assert logistic["score"].is_between(0, 1).all()


def test_lab_free_and_tested_only_baselines() -> None:
    measurements, variants = synthetic.panel()
    evidence = baselines.evidence_features(measurements, variants)
    lab = baselines.lab_columns(evidence)
    assert lab and not any(c.startswith("x_alphagenome") for c in lab)
    assert not set(lab) & set(baselines.without_lab(evidence).columns)
    flags = baselines.tested_only(evidence)
    for column in lab:  # who was tested is kept, what was measured is not
        assert flags[column].is_null().to_list() == evidence[column].is_null().to_list()
        assert set(flags[column].drop_nulls()) == {1.0}
    names = ("logistic_no_lab", "lightgbm_no_lab", "lightgbm_tested_only")
    scored, _ = baselines.baseline_scores(
        names, variants, measurements, pl.DataFrame(), synthetic.Path("/nonexistent")
    )
    assert set(scored) == set(names)
    for table in scored.values():
        assert table.height == variants.height
        assert table["score"].is_between(0, 1).all()


def test_shuffle_keeps_label_counts_per_gene() -> None:
    _, variants = synthetic.panel()
    # unlabelled variants (no label) are present in real runs and stay unlabelled
    variants = variants.with_columns(
        label=pl.when(pl.col("is_labelled")).then(pl.col("label")).otherwise(None)
    )
    assert variants["label"].null_count() > 0
    shuffled = experiments.shuffled_labels(variants, seed=1)
    count = lambda t: t.group_by("gene_id", "label").len().sort("gene_id", "label")  # noqa: E731
    assert count(shuffled).equals(count(variants))
    assert not shuffled["label"].equals(variants.sort(["gene_id"])["label"])


def test_shuffle_handles_long_runs_of_unlabelled_variants() -> None:
    # Polars infers a type from the leading values: 200 missing labels before the first label
    # once broke the rebuild of the label column
    n = 200
    variants = pl.DataFrame(
        {
            "variant_key": [f"a{i:03d}" for i in range(n)] + ["b0", "b1"],
            "gene_id": ["G"] * (n + 2),
            "is_labelled": [False] * n + [True, True],
            "label": [None] * n + ["pathogenic", "benign"],
        },
        schema_overrides={"label": pl.Utf8},
    )
    shuffled = experiments.shuffled_labels(variants, seed=0)
    assert shuffled["label"].dtype == pl.Utf8
    assert shuffled["label"].null_count() == n
    assert sorted(shuffled["label"].drop_nulls()) == ["benign", "pathogenic"]


def test_circularity_subsets_drop_flagged_labels() -> None:
    table = pl.DataFrame(
        {
            "label": ["pathogenic"] * 3,
            "cites_mpra": [True, False, False],
            "functional_evidence_text": [False, True, False],
            "computational_evidence_text": [False, False, False],
        }
    )
    subsets = experiments.circularity_subsets(table)
    assert subsets["exclude_mpra_cited"].height == 2
    assert subsets["exclude_all_circular"].height == 1


def test_temporal_set_takes_newly_labelled_variants() -> None:
    variants = pl.DataFrame(
        {"variant_key": ["a", "b", "c"], "gene_id": ["G"] * 3, "is_labelled": [False, True, False]}
    )
    holdout = pl.DataFrame(
        {"variant_key": ["a", "b", "c"], "label": ["pathogenic", "benign", "vus"]}
    )
    scores = pl.DataFrame(
        {
            "variant_key": ["a", "b", "c"],
            "gene_id": ["G"] * 3,
            "score_full": [1.0, 2.0, 3.0],
            "p_full": [0.7, 0.8, 0.9],
        }
    )
    temporal = experiments.temporal_set(variants, holdout, scores)
    assert temporal.select("variant_key", "label", "score").rows() == [("a", "pathogenic", 1.0)]


def test_calibrate_all_leaves_out_of_scope_uncalibrated() -> None:
    _, variants = synthetic.panel()
    table = variants.with_columns(
        score=pl.when(pl.col("label") == "pathogenic").then(2.0).otherwise(-1.0),
        in_scope=pl.col("gene_id") != "G_UNK",
    )
    fit = MixtureFit(
        ((0.0, -1.0, 1.0), (0.0, 2.0, 1.0)), np.array([[0.0, 1.0], [1.0, 0.0], [0.8, 0.2]])
    )
    calibrated, results = calibrate_all(
        table, CalibrationConfig(min_labels=3, n_bootstraps=5, n_jobs=1), 0, lambda *_: fit
    )
    outside = calibrated.filter(pl.col("calibration_group") == "out_of_scope")
    assert outside.height == variants.filter(pl.col("gene_id") == "G_UNK").height
    assert set(outside["strength"]) == {"out_of_scope"}
    assert results["rich"].evaluable
    assert calibrated.filter(pl.col("calibration_group") == "rich")["points"].null_count() == 0


def _child_refit(
    kind: str, name: str, inputs: dict[str, Path], config: RunConfig, out: Path
) -> None:
    """Stands in for a Layer 5 refit; records which process ran it."""
    rows = pl.read_parquet(inputs["variants"]).height
    pl.DataFrame({"name": [name], "rows": [rows], "pid": [os.getpid()]}).write_parquet(out)


def test_refits_run_in_their_own_process_and_are_reused_only_while_unchanged(
    tmp_path: Path,
) -> None:
    config = load_run_config(Path(__file__).parents[2] / "configs/run_v1.yaml")
    inputs = {"variants": tmp_path / "variants.parquet"}
    pl.DataFrame({"x": [1, 2, 3]}).write_parquet(inputs["variants"])
    directory = tmp_path / "refits"

    def run(cfg: RunConfig) -> tuple[pl.DataFrame, bool]:
        return refits.refit_table(
            "ablation", "no_conservation", inputs, cfg, directory, _child_refit
        )

    first, reused = run(config)
    assert not reused and first["rows"].item() == 3
    assert first["pid"].item() != os.getpid()  # a child process did the work
    again, reused = run(config)
    assert reused and again["pid"].item() == first["pid"].item()

    # changed data, model settings or seed: refitted, never the stale result
    pl.DataFrame({"x": [1, 2, 3, 4]}).write_parquet(inputs["variants"])
    changed, reused = run(config)
    assert not reused and changed["rows"].item() == 4
    stage1 = config.model.stage1.model_copy(update={"steps": 10})
    _, reused = run(
        config.model_copy(update={"model": config.model.model_copy(update={"stage1": stage1})})
    )
    assert not reused
    _, reused = run(config.model_copy(update={"seed": config.seed + 1}))
    assert not reused
