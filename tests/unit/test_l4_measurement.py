from __future__ import annotations

import json
from pathlib import Path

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


# --- v1.1 gap-rule designs (gap_rule.py) -----------------------------------------------------


def _ag_queue_case() -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    from regvar.schema import evidence_frame

    evidence = evidence_frame(
        [
            _alphagenome("gap", "G", "alphagenome_expression", {}),
            _alphagenome("cal", "G", "alphagenome_expression", {}),
            _alphagenome("t1", "T", "alphagenome_expression", {}),
        ]
    ).with_columns(relevance=pl.lit("primary"))
    queues = pl.DataFrame(
        {
            "variant_key": ["gap", "cal"],
            "gene_id": ["G", "G"],
            "alphagenome_modality": ["alphagenome_expression"] * 2,
            "purpose": ["gap", "calibration"],
        }
    )
    variants = pl.DataFrame(
        {
            "variant_key": ["gap", "cal", "t1"],
            "gene_id": ["G", "G", "T"],
            "region_class": ["utr3"] * 3,
            "tss_distance": [10] * 3,
        }
    )
    return evidence, queues, variants


def test_gap_rule_off_scores_every_queued_alphagenome_record() -> None:
    evidence, queues, variants = _ag_queue_case()
    rows = measurements.alphagenome_measurements(evidence, queues, variants, "off")
    scoring = dict(rows.select("variant_key", "scoring_use").rows())
    assert scoring == {"gap": True, "cal": True, "t1": False}  # training variants never score


def test_strict_gap_rule_also_scores_the_extra_gaps() -> None:
    evidence, queues, variants = _ag_queue_case()
    extra = pl.DataFrame(
        {"variant_key": ["cal"], "gene_id": ["G"], "modality": ["alphagenome_expression"]}
    )
    strict = measurements.alphagenome_measurements(evidence, queues, variants, "strict")
    promoted = measurements.alphagenome_measurements(evidence, queues, variants, "strict", extra)
    assert dict(strict.select("variant_key", "scoring_use").rows())["cal"] is False
    assert dict(promoted.select("variant_key", "scoring_use").rows()) == {
        "gap": True,
        "cal": True,
        "t1": False,
    }


def _panel() -> pl.DataFrame:
    return pl.DataFrame({"gene_symbol": ["SHH", "LDLR"], "gene_id": ["S", "L"]})


def test_unobservable_table_is_checked(tmp_path: Path) -> None:
    from regvar.l4_measurement import gap_rule

    header = "gene_symbol\tgene_id\tmodality\trationale\n"
    good = tmp_path / "good.tsv"
    good.write_text(header + "SHH\tS\tmpra\tectopic expression\n")
    assert gap_rule.load_unobservable(good, _panel()).rows() == [("S", "mpra")]
    for name, row, message in [
        ("computed", "SHH\tS\talphagenome_activity\tx\n", "not lab modalities"),
        ("unknown", "SHH\tL\tmpra\tx\n", "not in the panel"),
        ("blank", "SHH\tS\tmpra\t \n", "rationale"),
    ]:
        path = tmp_path / f"{name}.tsv"
        path.write_text(header + row)
        with pytest.raises(ValueError, match=message):
            gap_rule.load_unobservable(path, _panel())


def test_unobservable_lab_leaves_the_score_and_alphagenome_fills_in() -> None:
    from regvar.l4_measurement import gap_rule

    blind = pl.DataFrame({"gene_id": ["S"], "modality": ["mpra"]})
    lab = pl.DataFrame(
        {
            "variant_key": ["a", "b", "c"],
            "gene_id": ["S", "S", "L"],
            "modality": ["mpra", "eqtl", "mpra"],
            "scoring_use": [True, True, True],
        }
    )
    marked = gap_rule.mark_unobservable(lab, blind)
    assert marked["scoring_use"].to_list() == [False, True, True]
    assert marked.columns == lab.columns

    # a: only the blind MPRA blocked the activity gap -> promoted
    # b: activity held back only by the blind MPRA -> promoted; its expression output is held
    #    back by an observable eQTL -> not promoted
    # c: an observable MPRA in another gene -> not promoted; d: already a gap -> not listed
    availability = pl.DataFrame(
        {
            "variant_key": ["a", "b", "b", "c", "d"],
            "gene_id": ["S", "S", "S", "L", "S"],
            "modality": ["mpra", "mpra", "eqtl", "mpra", "mpra"],
            "status": [
                "observed_positive",
                "tested_null",
                "observed_positive",
                "observed_positive",
                "absent",
            ],
        }
    )
    queues = pl.DataFrame(
        {
            "variant_key": ["a", "b", "b", "c", "d"],
            "gene_id": ["S", "S", "S", "L", "S"],
            "alphagenome_modality": [
                "alphagenome_activity",
                "alphagenome_activity",
                "alphagenome_expression",
                "alphagenome_activity",
                "alphagenome_activity",
            ],
            "purpose": ["calibration"] * 4 + ["gap"],
        }
    )
    promoted = gap_rule.unobservable_gaps(availability, queues, blind)
    assert promoted.rows() == [
        ("a", "S", "alphagenome_activity"),
        ("b", "S", "alphagenome_activity"),
    ]


def test_variants_an_unobservable_assay_tested_are_flagged() -> None:
    from regvar.l4_measurement import gap_rule

    blind = pl.DataFrame({"gene_id": ["S"], "modality": ["mpra"]})
    # a: tested by the blind MPRA (its record stays for fitting, out of the score) -> flagged
    # b: only AlphaGenome; c: the same assay in another gene; d: another assay in the same gene
    measurements = pl.DataFrame(
        {
            "variant_key": ["a", "a", "b", "c", "d"],
            "gene_id": ["S", "S", "S", "L", "S"],
            "kind": ["lab", "alphagenome", "alphagenome", "lab", "lab"],
            "modality": ["mpra", "alphagenome_activity", "alphagenome_activity", "mpra", "eqtl"],
            "scoring_use": [False, True, True, True, True],
        }
    )
    assert gap_rule.unobservable_variants(measurements, blind).rows() == [("a", "S")]
    variants = pl.DataFrame({"variant_key": ["d", "c", "b", "a", "e"], "gene_id": list("SLSSS")})
    flagged = gap_rule.flag_unobservable(variants, measurements, blind)
    assert flagged.select("variant_key", "gene_id").equals(variants)  # order kept
    assert flagged["mechanism_unobservable"].to_list() == [False, False, False, True, False]
    none = gap_rule.flag_unobservable(variants, measurements, None)
    assert not none["mechanism_unobservable"].any()
