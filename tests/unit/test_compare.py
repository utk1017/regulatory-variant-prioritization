from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl
import pytest
from sklearn.metrics import roc_auc_score

from regvar.evaluation import compare


def test_rank_auroc_matches_sklearn_with_ties() -> None:
    rng = np.random.default_rng(0)
    y = rng.random(200) < 0.3
    scores = np.vstack([rng.normal(size=200).round(1), y + rng.normal(size=200)])
    expected = [roc_auc_score(y, s) for s in scores]
    np.testing.assert_allclose(compare.auroc(y, scores), expected)
    assert np.isnan(compare.auroc(np.ones(3, bool), scores[:, :3])).all()


def test_identical_runs_have_zero_paired_differences() -> None:
    rng = np.random.default_rng(1)
    y = rng.random(100) < 0.4
    s = rng.normal(size=100) + y
    draws = compare.paired_bootstrap(y, np.vstack([s, s]), 200, seed=0)
    assert draws.shape == (200, 2)
    np.testing.assert_array_equal(draws[:, 0], draws[:, 1])
    genes = np.array([f"g{i % 7}" for i in range(100)])
    clustered = compare.paired_bootstrap(y, np.vstack([s, s]), 50, seed=0, clusters=genes)
    assert clustered.shape[1] == 2


def _run(run_id: str, score: np.ndarray, table: pl.DataFrame) -> compare.RunScores:
    return compare.RunScores(
        run_id, Path(f"{run_id}.yaml"), Path("s"), table.with_columns(score=score)
    )


def _table(n: int = 120, seed: int = 2) -> tuple[pl.DataFrame, np.ndarray]:
    rng = np.random.default_rng(seed)
    y = rng.random(n) < 0.5
    genes = np.array(["LDLR", "SHH", "F9"])[np.arange(n) % 3]
    table = pl.DataFrame(
        {
            "variant_key": [f"v{i}" for i in range(n)],
            "gene_id": genes,
            "label": np.where(y, "pathogenic", "benign"),
            "stratum": np.where(np.arange(n) % 2 == 0, "rich", "sparse"),
            "gene_symbol": genes,
            "lab_modalities": np.where(np.arange(n) % 4 == 0, "splicing_assay", "mpra"),
        }
    )
    return table, y


def test_compare_reports_paired_differences_from_the_reference() -> None:
    table, y = _table()
    rng = np.random.default_rng(3)
    weak = y + rng.normal(0, 2.0, len(y))
    strong = y + rng.normal(0, 0.3, len(y))
    result = compare.compare(
        [_run("ref", weak, table), _run("better", strong, table)], 300, seed=0, min_per_class=5
    )
    groups = set(result["group"])
    assert {"in_scope", "rich", "sparse", "splicing_assay", "rich_without_splicing_assay"} <= groups
    assert {"gene:LDLR", "gene:SHH", "gene:F9"} <= groups
    row = result.filter((pl.col("group") == "in_scope") & (pl.col("run_id") == "better")).row(
        0, named=True
    )
    assert row["delta"] > 0.1 and row["delta_lo"] > 0 and row["p_not_better"] < 0.05
    assert row["delta_lo_gene"] is not None  # pooled groups also get the gene-cluster interval
    gene_row = result.filter((pl.col("group") == "gene:LDLR") & (pl.col("run_id") == "better"))
    assert gene_row["delta_lo_gene"].is_null().all()
    reference = result.filter(pl.col("run_id") == "ref")
    assert reference["delta"].is_null().all()


def test_baselines_join_as_runs_with_paired_contrasts() -> None:
    table, y = _table()
    rng = np.random.default_rng(4)
    design = _run("design", y + rng.normal(0, 0.3, len(y)), table)
    weak = y + rng.normal(0, 2.0, len(y))
    scores = table.select("variant_key", "gene_id").with_columns(
        score=pl.Series(np.where(np.arange(len(y)) < 3, np.nan, weak))
    )
    baseline = compare.baseline_run(design, "weak", scores.reverse(), Path("weak.parquet"))
    assert baseline.run_id == "baseline:weak"
    assert baseline.table["imputed"].sum() == 3  # unscorable: median score, counted
    assert baseline.table["score"].null_count() == 0
    runs = [design, baseline]
    groups = compare.bootstrap_groups(runs, 300, seed=0, min_per_class=5)
    main = compare.comparison_table(runs, groups)
    contrasts = compare.contrast_table(runs, groups, [(0, 1)])
    m = main.filter((pl.col("group") == "in_scope") & (pl.col("run_id") == "baseline:weak"))
    c = contrasts.filter(pl.col("group") == "in_scope").row(0, named=True)
    assert m["n_missing"].item() == 3
    assert c["run_id"] == "design" and c["versus"] == "baseline:weak"
    assert c["delta"] == pytest.approx(-m["delta"].item())  # same resamples, opposite sign
    assert c["delta_lo"] == pytest.approx(-m["delta_hi"].item())
    assert c["delta"] > 0.1 and c["delta_lo"] > 0 and c["delta_lo_gene"] is not None


def test_compare_refuses_runs_on_different_data() -> None:
    table, y = _table()
    flipped = "benign" if table["label"][0] == "pathogenic" else "pathogenic"
    other = table.with_columns(
        label=pl.when(pl.col("variant_key") == "v0").then(pl.lit(flipped)).otherwise("label")
    )
    with pytest.raises(ValueError, match="differ in labelled variants"):
        compare.compare(
            [_run("a", y * 1.0, table), _run("b", y * 1.0, other)], 10, 0, min_per_class=5
        )
