from __future__ import annotations

import json

import numpy as np
import polars as pl
import pytest

from regvar.config import MeasurementConfig
from regvar.l4_measurement import measurements
from regvar.l4_measurement.power import detection_power
from tests.helpers import record


def test_power_grows_as_the_standard_error_shrinks() -> None:
    power = detection_power(0.5, np.array([0.05, 0.25, 5.0, 0.0]), 0.05)
    assert power[0] > 0.99
    assert 0.4 < power[1] < 0.6  # effect = 2 SE at alpha 0.05: about half
    assert power[2] == pytest.approx(0.05, abs=0.01)  # hopeless test: power ~ alpha
    assert np.isnan(power[3])


def _relevance(rows: list[dict[str, object]], relevance: str = "primary") -> pl.DataFrame:
    from regvar.schema import evidence_frame

    return evidence_frame(rows).with_columns(relevance=pl.lit(relevance))


def test_lab_rows_weight_tested_nulls_by_power() -> None:
    evidence = _relevance(
        [
            record(variant_key="v1", effect=-1.2, se=0.1, status="observed_positive"),
            record(variant_key="v2", effect=0.01, se=0.5, status="tested_null"),
            record(variant_key="v3", modality="conservation", source_type="computational"),
        ]
    )
    lab = measurements.lab_measurements(evidence, MeasurementConfig())
    weights = dict(lab.select("variant_key", "weight").rows())
    assert set(weights) == {"v1", "v2"}  # conservation is not a stage-1 channel
    assert weights["v1"] == 1.0
    assert weights["v2"] == pytest.approx(detection_power(0.5, np.array([0.5]), 0.05)[0])
    assert lab.row(0, named=True)["tier"] == 1


def _alphagenome(
    variant: str, gene: str, modality: str, purpose_extra: dict[str, object]
) -> dict[str, object]:
    extra = {
        "condition": "CL:0000182",
        "role": "disease_primary",
        "imputation": "imputed_supported",
        "n_tracks": 2,
        "track_sd": 0.1,
        "window_start": 0,
        "gene_coverage": "full_gene",
        "variant_offset": 2000,
        "signed": True,
    } | purpose_extra
    return {
        "variant_key": variant,
        "gene_id": gene,
        "modality": modality,
        "channel": "rna_seq",
        "source_type": "computational",
        "dataset": "alphagenome",
        "dataset_version": "2",
        "resolution": "allele",
        "context_curie": "CL:0000182",
        "match_quality": "parent",
        "effect": -0.3,
        "status": "observed_positive",
        "extra": json.dumps(extra),
    }


def test_alphagenome_rows_follow_the_gap_rule_and_carry_covariates() -> None:
    from regvar.schema import evidence_frame

    evidence = evidence_frame(
        [
            _alphagenome("v1", "G", "alphagenome_expression", {}),
            _alphagenome("v2", "G", "alphagenome_expression", {"imputation": "observed"}),
            _alphagenome("t1", "T", "alphagenome_expression", {}),
        ]
    ).with_columns(relevance=pl.lit("primary"))
    queues = pl.DataFrame(
        {
            "variant_key": ["v1", "v2"],
            "gene_id": ["G", "G"],
            "alphagenome_modality": ["alphagenome_expression"] * 2,
            "purpose": ["gap", "calibration"],
        }
    )
    variants = pl.DataFrame(
        {
            "variant_key": ["v1", "v2", "t1"],
            "gene_id": ["G", "G", "T"],
            "region_class": ["utr3", "promoter", "utr3"],
            "tss_distance": [999_000, -50, 10],
        }
    )
    rows = measurements.alphagenome_measurements(evidence, queues, variants)
    by = {r["variant_key"]: r for r in rows.iter_rows(named=True)}
    assert by["v1"]["scoring_use"] and not by["v2"]["scoring_use"]
    assert not by["t1"]["scoring_use"]  # no queue row: a training variant
    assert by["v1"]["group"] == "alphagenome_expression:rna_seq"
    assert by["v1"]["log_distance_kb"] == pytest.approx(3.0, abs=1e-3)
    assert by["v1"]["match_parent"] == 1.0 and by["v1"]["imputed"] == 1.0
    assert by["v2"]["imputed"] == 0.0 and by["v2"]["region_utr3"] == 0.0
    assert by["v1"]["region_utr3"] == 1.0


def test_build_marks_training_rows_and_scales_each_group() -> None:
    evidence = _relevance(
        [
            record(variant_key="v1", gene_id="G", effect=-2.0, se=0.2),
            record(variant_key="v2", gene_id="G", effect=1.0, se=0.2, context_curie="X:1"),
            record(variant_key="t1", gene_id="T", effect=2.0, se=0.2),
        ],
        relevance="none",
    )
    lab = measurements.lab_measurements(evidence, MeasurementConfig())
    no_alphagenome = lab.head(0).with_columns(**{c: pl.lit(0.0) for c in measurements.COVARIATES})
    table, scales = measurements.build(
        lab,
        no_alphagenome,
        pl.DataFrame({"variant_key": ["t1"], "gene_id": ["T"]}),
        1e-3,
    )
    by = {r["variant_key"]: r for r in table.iter_rows(named=True)}
    assert by["t1"]["training_only"] and not by["t1"]["scoring_use"]
    assert by["t1"]["relevance_level"] == 0  # training records count as primary
    assert by["v1"]["relevance_level"] == 2
    # three values cannot be ranked meaningfully: the group is divided by its RMS effect
    assert scales.row(0, named=True)["method"] == "rms"
    scale = scales.row(0, named=True)["rms"]
    assert scale == pytest.approx(np.sqrt((4 + 1 + 4) / 3))
    assert by["v1"]["y"] == pytest.approx(-2.0 / scale)
    assert by["v1"]["se_y"] == pytest.approx(0.2 / scale)


def test_normal_scores_keep_sign_zero_and_order_and_tame_heavy_tails() -> None:
    rng = np.random.default_rng(0)
    effect = rng.standard_t(1.5, size=5000) * 0.01  # AlphaGenome-like: most ~0, a few huge
    effect[:50] = 0.0
    y, _ = measurements.normal_scores(effect, np.zeros_like(effect))
    assert np.all(np.sign(y) == np.sign(effect))
    assert np.all(y[:50] == 0.0)
    order = np.argsort(np.abs(effect))
    assert np.all(np.diff(np.abs(y)[order]) >= -1e-12)  # same order of |effect|
    assert np.std(y) == pytest.approx(1.0, abs=0.05)
    assert abs(float(np.mean(y**4)) / float(np.mean(y**2)) ** 2 - 3.0) < 0.3  # normal kurtosis


def test_normal_scores_carry_standard_errors_through_the_local_slope() -> None:
    rng = np.random.default_rng(1)
    effect = rng.normal(0.0, 2.0, size=20000)  # already normal: the map is ~ effect / 2
    y, se_y = measurements.normal_scores(effect, np.full_like(effect, 0.1))
    central = np.abs(effect) < 2.0
    assert np.median(np.abs(y[central] - effect[central] / 2)) < 0.02
    assert np.median(se_y[central]) == pytest.approx(0.05, rel=0.05)
    _, se_zero = measurements.normal_scores(np.array([0.0, *effect]), np.full(effect.size + 1, 0.1))
    assert 0.0 < se_zero[0] < 0.2  # a tested-null keeps a finite, positive SE


def test_standardise_ranks_continuous_groups_and_scales_coded_ones() -> None:
    rng = np.random.default_rng(2)
    rows = pl.DataFrame(
        {
            "group": ["ag"] * 500 + ["coded"] * 4,
            "effect": [*(rng.standard_t(2, size=500) * 3.0), 1.0, 0.5, 0.0, 1.0],
            "se": [None] * 500 + [0.25] * 4,
        }
    )
    scaled, scales = measurements.standardise(rows, min_scale=1e-3)
    method = dict(scales.select("group", "method").rows())
    assert method == {"ag": "rank", "coded": "rms"}
    ag = scaled.filter(pl.col("group") == "ag")
    assert ag["y"].std() == pytest.approx(1.0, abs=0.1)
    assert (ag["se_y"] == 0.0).all()  # AlphaGenome predictions carry no SE
    coded = scaled.filter(pl.col("group") == "coded")
    rms = float(np.sqrt((1 + 0.25 + 0 + 1) / 4))
    assert coded["y"].to_list() == pytest.approx([1 / rms, 0.5 / rms, 0.0, 1 / rms])
    assert coded["se_y"].to_list() == pytest.approx([0.25 / rms] * 4)
