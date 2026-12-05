from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import polars as pl
import pytest
from numpy.typing import NDArray

from regvar.config import CalibrationConfig
from regvar.l6_calibration.calibrate import (
    StratumResult,
    assign,
    calibrate_stratum,
    monotone,
    sample_index,
    score_ranges,
)
from regvar.l6_calibration.masking import masked_records
from regvar.l6_calibration.mixture import MixtureFit, points_from_lr, posterior, strength
from regvar.l6_calibration.run import load_results, load_saved_fits, save_bootstraps

FIT = MixtureFit(
    components=((0.0, -1.0, 1.0), (0.0, 2.0, 1.0)),
    weights=np.array([[0.0, 1.0], [1.0, 0.0], [0.8, 0.2]]),  # P, B, population (20% P)
)


def thresholds(
    prior: float, point_values: Sequence[int]
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    lr_p = 350.0 ** (np.asarray(point_values) / 8)
    return lr_p, 1 / lr_p


def test_mixture_likelihood_ratio_and_prior() -> None:
    assert FIT.log_lr(np.array([0.5]))[0] == pytest.approx(0.0, abs=1e-9)  # midpoint
    assert FIT.log_lr(np.array([3.0]))[0] > 0 > FIT.log_lr(np.array([-2.0]))[0]
    rng = np.random.default_rng(0)
    population = np.concatenate([rng.normal(2, 1, 200), rng.normal(-1, 1, 800)])
    assert FIT.prior(population) == pytest.approx(0.2, abs=0.04)
    assert posterior(np.array([0.0]), 0.2)[0] == pytest.approx(0.2)
    assert MixtureFit.from_dict(FIT.to_dict()).components == FIT.components


def test_points_take_the_largest_reached_threshold() -> None:
    lr_p, lr_b = thresholds(0.1, range(1, 9))
    log_lr = np.log(np.array([1.0, lr_p[0] * 1.01, lr_p[3] * 1.01, 1e9, lr_b[1] / 1.01]))
    assert points_from_lr(log_lr, lr_p, lr_b, range(1, 9)).tolist() == [0, 1, 4, 8, -2]
    assert [strength(p) for p in (0, 1, -3, 5, 8, None)] == [
        "indeterminate",
        "pathogenic_supporting",
        "benign_moderate",
        "pathogenic_strong",
        "pathogenic_very_strong",
        "not_evaluable",
    ]


def test_samples_never_treat_the_population_as_benign() -> None:
    table = pl.DataFrame(
        {
            "label": ["pathogenic", "benign", None, "benign", None],
            "is_labelled": [True, True, False, True, False],
            "is_population": [False, False, True, True, False],
        }
    )
    assert sample_index(table).tolist() == [0, 1, 2, 1, -1]


def _fake_fit(*_: object) -> MixtureFit:
    return FIT


def _data(n_labels: int) -> tuple[NDArray[np.float64], NDArray[np.int64]]:
    rng = np.random.default_rng(1)
    scores = np.concatenate(
        [rng.normal(2, 1, n_labels), rng.normal(-1, 1, n_labels), rng.normal(0, 1.5, 50)]
    )
    samples = np.concatenate([np.zeros(n_labels), np.ones(n_labels), np.full(50, 2)]).astype(
        np.int64
    )
    return scores, samples


def test_stratum_needs_enough_labels_of_each_class() -> None:
    config = CalibrationConfig(min_labels=20, n_bootstraps=3, n_jobs=1)
    scores, samples = _data(10)
    result = calibrate_stratum("rich", scores, samples, config, 0, fit_fn=_fake_fit)
    quick = calibrate_stratum("rich", scores, samples, config, 0, fit_fn=_fake_fit, bootstrap=False)
    assert quick.bootstrap_fits == [] and quick.prior == result.prior
    np.testing.assert_allclose(
        assign(quick, scores, config)["posterior"].to_numpy(),
        assign(result, scores, config)["posterior"].to_numpy(),
    )
    assert not result.evaluable and result.counts["pathogenic"] == 10
    assigned = assign(result, scores, config, thresholds)
    assert assigned["points"].null_count() == len(scores)


def test_points_require_95_percent_of_bootstraps() -> None:
    config = CalibrationConfig(min_labels=5, n_bootstraps=20, n_jobs=1)
    scores, samples = _data(30)
    result = calibrate_stratum("sparse", scores, samples, config, 0, fit_fn=_fake_fit)
    assert result.evaluable and len(result.bootstrap_fits) == 20
    strong = assign(result, np.array([6.0, -5.0, 0.5]), config, thresholds)
    assert strong["points"].to_list()[2] == 0
    assert strong["points"].to_list()[0] > 0 > strong["points"].to_list()[1]
    # one in five bootstraps disagreeing (a flat fit) is more than 5%: no strength survives
    flat = MixtureFit(((0.0, 0.0, 1.0),), np.ones((3, 1)))
    result.bootstrap_fits[:4] = [flat] * 4
    weak = assign(result, np.array([6.0]), config, thresholds)
    assert weak["points"].to_list() == [0]
    ranges = score_ranges(result, config, thresholds, lo=-6, hi=6, n_grid=50)
    assert all(r["points"] != 0 for r in ranges)


def test_fixed_prior_is_used_and_the_estimate_still_reported() -> None:
    scores, samples = _data(30)
    estimated = calibrate_stratum(
        "sparse",
        scores,
        samples,
        CalibrationConfig(min_labels=5, n_bootstraps=6, n_jobs=1),
        0,
        fit_fn=_fake_fit,
    )
    config = CalibrationConfig(min_labels=5, n_bootstraps=6, n_jobs=1, prior_override=0.0441)
    fixed = calibrate_stratum("sparse", scores, samples, config, 0, fit_fn=_fake_fit)
    assert estimated.prior_source == "estimated" and fixed.prior_source == "fixed"
    assert fixed.prior == 0.0441 and fixed.bootstrap_priors == [0.0441] * 6
    assert fixed.estimated_prior == estimated.prior
    assert fixed.bootstrap_estimated_priors == estimated.bootstrap_priors
    summary = fixed.summary()
    assert summary["prior_ci95"] is None and summary["estimated_prior_ci95"] is not None
    np.testing.assert_allclose(
        assign(fixed, scores, config)["posterior"].to_numpy(),
        posterior(FIT.log_lr(scores), 0.0441),
    )


def test_saved_fits_are_reused_without_refitting_and_only_for_the_same_data(
    tmp_path: Path,
) -> None:
    scores, samples = _data(30)
    first = CalibrationConfig(min_labels=5, n_bootstraps=6, n_jobs=1)
    original = calibrate_stratum("sparse", scores, samples, first, 0, fit_fn=_fake_fit)
    original.bootstrap_fits.pop(2)  # a failed resample stays failed when reused
    original.bootstrap_index.pop(2)
    original.bootstrap_estimated_priors.pop(2)
    (tmp_path / "strata.json").write_text(json.dumps({"sparse": original.summary()}))
    save_bootstraps(tmp_path / "bootstrap_fits.json.gz", {"sparse": original})
    saved = load_saved_fits(tmp_path)["sparse"]

    def no_refit(*_: object) -> MixtureFit:
        raise AssertionError("refitted")

    second = first.model_copy(update={"prior_override": 0.0441})
    reused = calibrate_stratum("sparse", scores, samples, second, 0, fit_fn=no_refit, saved=saved)
    assert reused.bootstrap_index == [0, 1, 3, 4, 5]
    assert reused.note == "1 bootstrap fits failed and were dropped"
    assert reused.estimated_prior == pytest.approx(original.estimated_prior)
    assert reused.bootstrap_estimated_priors == pytest.approx(original.bootstrap_estimated_priors)
    assert reused.prior == 0.0441
    with pytest.raises(ValueError, match="other data or fit settings"):
        calibrate_stratum("sparse", scores + 0.1, samples, second, 0, fit_fn=no_refit, saved=saved)
    with pytest.raises(ValueError, match="other data or fit settings"):
        more = second.model_copy(update={"n_bootstraps": 7})
        calibrate_stratum("sparse", scores, samples, more, 0, fit_fn=no_refit, saved=saved)


def test_monotone_points_never_fall_as_the_score_rises() -> None:
    # a rule that dips at both ends: 0 below -3, benign -1 to -1, 2 then 5, and 3 at the top
    def dipping(x: NDArray[np.float64]) -> NDArray[np.int64]:
        return np.select([x < -3, x < -1, x < 1, x < 2, x < 3], [0, -1, 0, 2, 5], default=3).astype(
            np.int64
        )

    scores = np.array([-5.0, -4.0, -2.0, 0.0, 1.5, 2.5, 3.5, 10.0, np.nan])
    points = monotone(dipping, scores, lo=-4.5, hi=4.0)
    # beyond [lo, hi] the end values; nothing falls; a missing score gets 0
    assert points.tolist() == [-1, -1, -1, 0, 2, 5, 5, 5, 0]
    # an inverted fit (benign evidence above pathogenic evidence) gives no points anywhere:
    # every score has pathogenic evidence below it and benign evidence above it
    inverted = monotone(lambda x: np.where(x < 0, 2, -1), np.array([-1.0, 1.0]), lo=-2, hi=2)
    assert inverted.tolist() == [0, 0]


def _result_with_bootstraps(locs: Sequence[float]) -> StratumResult:
    """A stratum whose bootstrap fits differ only in where the pathogenic component sits."""

    def fit(loc: float) -> MixtureFit:
        return MixtureFit(((0.0, -1.0, 1.0), (0.0, loc, 1.0)), FIT.weights)

    return StratumResult(
        "rich",
        True,
        {"pathogenic": 30, "benign": 30, "population": 50},
        fit=FIT,
        prior=0.1,
        bootstrap_fits=[fit(loc) for loc in locs],
        bootstrap_priors=[0.1] * len(locs),
        score_range=(-3.0, 4.0),
    )


def test_posterior_can_come_from_the_bootstrap_median() -> None:
    result = _result_with_bootstraps([1.0, 2.5, 4.0])
    scores = np.array([-2.0, 0.5, 3.0])
    full = assign(result, scores, CalibrationConfig(), thresholds)
    np.testing.assert_allclose(full["log_lr"].to_numpy(), FIT.log_lr(scores))
    by_median = CalibrationConfig(posterior_from="bootstrap_median")
    median = assign(result, scores, by_median, thresholds)
    expected = np.median([f.log_lr(scores) for f in result.bootstrap_fits], axis=0)
    np.testing.assert_allclose(median["log_lr"].to_numpy(), expected)
    np.testing.assert_allclose(median["posterior"].to_numpy(), posterior(expected, 0.1))
    assert median["points"].to_list() == full["points"].to_list()  # points: the 95% rule only


def test_monotone_points_need_the_score_range() -> None:
    result = _result_with_bootstraps([2.0, 2.0])
    config = CalibrationConfig(monotone_points=True)
    ranked = assign(result, np.array([-2.0, 0.0, 2.0, 6.0]), config, thresholds)["points"]
    assert ranked.to_list() == sorted(ranked.to_list())
    result.score_range = None
    with pytest.raises(ValueError, match="score range"):
        assign(result, np.array([0.0]), config, thresholds)


def test_unobservable_variants_get_no_benign_points() -> None:
    config = CalibrationConfig(min_labels=5, n_bootstraps=20, n_jobs=1)
    scores, samples = _data(30)
    result = calibrate_stratum("sparse", scores, samples, config, 0, fit_fn=_fake_fit)
    both = np.array([6.0, -5.0])
    plain = assign(result, both, config, thresholds)["points"].to_list()
    assert plain[0] > 0 > plain[1]
    blind = assign(result, both, config, thresholds, unobservable=np.array([True, True]))
    assert blind["points"].to_list() == [plain[0], 0]  # pathogenic points stay possible
    with pytest.raises(ValueError, match="rows"):
        assign(result, both, config, thresholds, unobservable=np.array([True]))


def test_score_range_is_saved_and_restored(tmp_path: Path) -> None:
    scores, samples = _data(30)
    config = CalibrationConfig(min_labels=5, n_bootstraps=3, n_jobs=1)
    original = calibrate_stratum("sparse", scores, samples, config, 0, fit_fn=_fake_fit)
    assert original.score_range == (float(scores.min()), float(scores.max()))
    (tmp_path / "strata.json").write_text(json.dumps({"sparse": original.summary()}))
    save_bootstraps(tmp_path / "bootstrap_fits.json.gz", {"sparse": original})
    assert load_results(tmp_path)["sparse"].score_range == original.score_range


def test_masking_keeps_only_alphagenome_records() -> None:
    measurements = pl.DataFrame(
        {
            "variant_key": ["v", "v", "v", "w"],
            "gene_id": ["G"] * 4,
            "kind": ["lab", "alphagenome", "alphagenome", "alphagenome"],
            "scoring_use": [True, False, True, True],
            "training_only": [False, False, False, False],
        }
    )
    masked = masked_records(measurements, pl.DataFrame({"variant_key": ["v"], "gene_id": ["G"]}))
    assert masked["kind"].to_list() == ["alphagenome", "alphagenome"]
    assert masked["scoring_use"].all()
