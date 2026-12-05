"""Calibrate one evidence stratum: mixture fit, prior, points with the bootstrap 95% rule."""

from __future__ import annotations

import hashlib
import warnings
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any

import numpy as np
import polars as pl
from joblib import Parallel, delayed
from numpy.typing import NDArray

from regvar.config import CalibrationConfig
from regvar.l6_calibration import excalibr_adapter
from regvar.l6_calibration.mixture import (
    BENIGN,
    PATHOGENIC,
    POPULATION,
    MixtureFit,
    points_from_lr,
    posterior,
)

POINT_VALUES = tuple(range(1, 9))  # Tavtigian: thresholds C^(p/8) for p = 1..8
FitFn = Callable[[NDArray[np.float64], NDArray[np.int64], int, int, int], MixtureFit]
ThresholdFn = Callable[[float, Sequence[int]], tuple[NDArray[np.float64], NDArray[np.float64]]]


def sample_index(table: pl.DataFrame) -> NDArray[np.int64]:
    """0 pathogenic, 1 benign, 2 population, -1 for rows in no calibration sample.

    Labelled variants count by their label; gnomAD-sample variants without a label form the
    population sample (never assumed benign).
    """
    label = table["label"].fill_null("")
    population = table["is_population"].fill_null(False) & ~table["is_labelled"].fill_null(False)
    return np.select(
        [(label == "pathogenic").to_numpy(), (label == "benign").to_numpy(), population.to_numpy()],
        [PATHOGENIC, BENIGN, POPULATION],
        default=-1,
    ).astype(np.int64)


@dataclass
class StratumResult:
    """One stratum's calibration.

    ``prior`` and ``bootstrap_priors`` are the priors used for posteriors and points: the fixed
    ``prior_override`` when it is set, else the estimates. ``estimated_prior`` and
    ``bootstrap_estimated_priors`` are always the EM estimates from the population sample, so
    they are reported as a diagnostic when the prior is fixed.
    """

    name: str
    evaluable: bool
    counts: dict[str, int]
    fit: MixtureFit | None = None
    prior: float | None = None
    bootstrap_fits: list[MixtureFit] = field(default_factory=list)
    bootstrap_priors: list[float] = field(default_factory=list)
    bootstrap_index: list[int] = field(default_factory=list)  # resample number of each fit
    estimated_prior: float | None = None
    bootstrap_estimated_priors: list[float] = field(default_factory=list)
    prior_source: str = "estimated"  # or "fixed" (prior_override)
    settings: dict[str, Any] = field(default_factory=dict)  # what the fits depend on
    note: str = ""
    score_range: tuple[float, float] | None = None  # calibration samples' scores (monotone points)

    def summary(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "stratum": self.name,
            "evaluable": self.evaluable,
            "counts": self.counts,
            "note": self.note,
        }
        if self.fit is not None and self.prior is not None:
            out |= {
                "prior": self.prior,
                "prior_source": self.prior_source,
                "prior_ci95": _ci95(self.bootstrap_priors)
                if self.prior_source == "estimated"
                else None,
                "estimated_prior": self.estimated_prior,
                "estimated_prior_ci95": _ci95(self.bootstrap_estimated_priors),
                "n_bootstraps": len(self.bootstrap_fits),
                "mixture": self.fit.to_dict(),
            }
            if self.score_range is not None:
                out["score_range"] = list(self.score_range)
        return out


@dataclass(frozen=True)
class SavedFits:
    """A stratum's mixture fits from an earlier run, reused so only priors and points are redone."""

    fit: MixtureFit | None
    bootstraps: dict[int, MixtureFit]  # resample number -> fit; failed resamples are absent
    settings: dict[str, Any]


def _ci95(values: Sequence[float]) -> list[float] | None:
    if not values:
        return None
    return [float(np.quantile(values, 0.025)), float(np.quantile(values, 0.975))]


def fit_settings(
    config: CalibrationConfig, seed: int, x: NDArray[np.float64], s: NDArray[np.int64]
) -> dict[str, Any]:
    """Everything the mixture fits depend on; saved fits are reused only if all of it matches."""
    data = np.ascontiguousarray(x, dtype=np.float64).tobytes()
    data += np.ascontiguousarray(s, dtype=np.int64).tobytes()
    return {
        "components": config.components,
        "fits_per_bootstrap": config.fits_per_bootstrap,
        "n_bootstraps": config.n_bootstraps,
        "seed": seed,
        "data_sha256": hashlib.sha256(data).hexdigest(),
    }


def bootstrap_resamples(samples: NDArray[np.int64], n: int, seed: int) -> list[NDArray[np.int64]]:
    """Per-sample resamples with replacement (pathogenic, benign and population separately)."""
    rng = np.random.default_rng(seed)
    groups = [np.flatnonzero(samples == k) for k in (PATHOGENIC, BENIGN, POPULATION)]
    return [
        np.concatenate([rng.choice(g, size=len(g), replace=True) for g in groups if len(g)])
        for _ in range(n)
    ]


def _safe_fit(fit_fn: FitFn, *args: Any) -> MixtureFit | None:
    try:
        return fit_fn(*args)
    except Exception:
        return None


def calibrate_stratum(
    name: str,
    scores: NDArray[np.float64],
    samples: NDArray[np.int64],
    config: CalibrationConfig,
    seed: int,
    fit_fn: FitFn = excalibr_adapter.fit_mixture,
    *,
    bootstrap: bool = True,
    saved: SavedFits | None = None,
) -> StratumResult:
    """Fit on the full stratum, then on per-sample bootstrap resamples.

    ``bootstrap=False`` keeps only the full fit: log LR and posterior are unchanged (they come
    from the full fit), but points then lack the 95% rule. Used where only posteriors matter.

    ``saved``: fits from an earlier run on the same data with the same fit settings (checked).
    Nothing is refitted; priors, points and everything else are computed as in a fresh run.
    """
    counts = {
        "pathogenic": int((samples == PATHOGENIC).sum()),
        "benign": int((samples == BENIGN).sum()),
        "population": int((samples == POPULATION).sum()),
    }
    if min(counts["pathogenic"], counts["benign"]) < config.min_labels:
        return StratumResult(
            name, False, counts, note=f"fewer than {config.min_labels} labels of a class"
        )
    if counts["population"] == 0 and config.prior_override is None:
        return StratumResult(name, False, counts, note="no population sample for the prior")
    keep = samples >= 0
    x, s = scores[keep], samples[keep]
    settings = fit_settings(config, seed, x, s)
    if saved is not None and (saved.fit is None or saved.settings != settings):
        raise ValueError(
            f"{name}: the saved fits were made from other data or fit settings; "
            "run without reusing them"
        )

    def estimate(fit: MixtureFit, xs: NDArray[np.float64], ss: NDArray[np.int64]) -> float:
        return fit.prior(xs[ss == POPULATION])

    has_population = counts["population"] > 0
    if saved is not None and saved.fit is not None:
        fit = saved.fit
    else:
        fit = fit_fn(x, s, config.components, config.fits_per_bootstrap, seed)
    result = StratumResult(
        name, True, counts, fit, settings=settings, score_range=(float(x.min()), float(x.max()))
    )
    if has_population:
        result.estimated_prior = estimate(fit, x, s)
    if bootstrap:
        resamples = bootstrap_resamples(s, config.n_bootstraps, seed)
        if saved is not None:
            fits = [saved.bootstraps.get(b) for b in range(len(resamples))]
        else:
            fits = Parallel(n_jobs=config.n_jobs, verbose=10)(  # verbose: progress on stderr
                delayed(_safe_fit)(
                    fit_fn,
                    x[idx],
                    s[idx],
                    config.components,
                    config.fits_per_bootstrap,
                    seed + b + 1,
                )
                for b, idx in enumerate(resamples)
            )
        for b, (boot, idx) in enumerate(zip(fits, resamples, strict=True)):
            if boot is not None:  # a failed resample is dropped, and counted below
                result.bootstrap_fits.append(boot)
                result.bootstrap_index.append(b)
                if has_population:
                    result.bootstrap_estimated_priors.append(estimate(boot, x[idx], s[idx]))
        dropped = config.n_bootstraps - len(result.bootstrap_fits)
        if dropped:
            result.note = f"{dropped} bootstrap fits failed and were dropped"
    else:
        result.note = "no bootstraps (posterior only)"
    if config.prior_override is not None:
        result.prior_source = "fixed"
        result.prior = config.prior_override
        result.bootstrap_priors = [config.prior_override] * len(result.bootstrap_fits)
    else:
        result.prior = result.estimated_prior
        result.bootstrap_priors = list(result.bootstrap_estimated_priors)
    return result


@lru_cache(maxsize=256)
def _thresholds(
    threshold_fn: ThresholdFn, prior: float
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    return threshold_fn(prior, POINT_VALUES)


def _fits(result: StratumResult) -> tuple[list[MixtureFit], list[float]]:
    """The fits and priors the 95% rule runs over (the full fit alone without bootstraps)."""
    assert result.fit is not None and result.prior is not None
    fits = result.bootstrap_fits or [result.fit]
    priors = result.bootstrap_priors or [result.prior]
    if len(fits) != len(priors):
        raise ValueError(f"{result.name}: {len(fits)} fits but {len(priors)} priors")
    return fits, priors


def _bootstrap_log_lr(result: StratumResult, scores: NDArray[np.float64]) -> NDArray[np.float64]:
    """(fits, n) log LR under each fit of the 95% rule."""
    return np.stack([fit.log_lr(scores) for fit in _fits(result)[0]])


def _rule_points(
    result: StratumResult,
    log_lrs: NDArray[np.float64],
    config: CalibrationConfig,
    threshold_fn: ThresholdFn,
) -> NDArray[np.int64]:
    """The 95% rule: each fit gives points at its own prior; a pathogenic strength is kept only
    if the ``percentile``-th percentile of the fits' points reaches it (benign: the mirror)."""
    priors = _fits(result)[1]
    boot_points = np.empty(log_lrs.shape, dtype=np.int64)
    for b, prior in enumerate(priors):
        lr_p, lr_b = _thresholds(threshold_fn, float(prior))
        boot_points[b] = points_from_lr(log_lrs[b], lr_p, lr_b, POINT_VALUES)
    pathogenic = np.floor(np.percentile(np.maximum(boot_points, 0), config.percentile, axis=0))
    benign = np.ceil(np.percentile(np.minimum(boot_points, 0), 100 - config.percentile, axis=0))
    return np.where(pathogenic > 0, pathogenic, np.where(benign < 0, benign, 0)).astype(np.int64)


def monotone(
    points_at: Callable[[NDArray[np.float64]], NDArray[np.int64]],
    scores: NDArray[np.float64],
    lo: float,
    hi: float,
    n_grid: int = 4001,
) -> NDArray[np.int64]:
    """Points that never fall as the score rises (v1.1, ``monotone_points``).

    ClinGen thresholds are one-sided (score >= t), so a pathogenic strength the rule reaches at
    some score counts for every higher score, and a benign strength for every lower score. Each
    score gets the strongest level reached at its own score or, on a grid over [lo, hi], at any
    lower score (pathogenic) or higher score (benign). [lo, hi] is the calibration samples'
    score range: scores beyond it get the end values, so mixture tails where no sample lies never
    set points. A score that would get both a pathogenic and a benign strength (a fit with benign
    evidence above pathogenic evidence) gets 0. Without monotone points the rule gave the six
    highest-scoring rich variants 4 and 3 points, below the 5 of lower scores, because few
    samples lie that high and the bootstrap fits spread out.
    """
    scores = np.asarray(scores, dtype=float)
    points = np.zeros(scores.shape, dtype=np.int64)
    finite = np.isfinite(scores)
    if not finite.any():
        return points
    grid = np.linspace(lo, hi, n_grid)
    on_grid = points_at(grid)
    up = np.maximum.accumulate(np.maximum(on_grid, 0))
    down = np.minimum.accumulate(np.minimum(on_grid, 0)[::-1])[::-1]
    x = np.clip(scores[finite], lo, hi)
    at = points_at(x)
    pathogenic = np.maximum(np.maximum(at, 0), up[np.searchsorted(grid, x, side="right") - 1])
    benign = np.minimum(np.minimum(at, 0), down[np.searchsorted(grid, x, side="left")])
    points[finite] = np.where(
        (pathogenic > 0) & (benign < 0), 0, np.where(pathogenic > 0, pathogenic, benign)
    )
    return points


def assign(
    result: StratumResult,
    scores: NDArray[np.float64],
    config: CalibrationConfig,
    threshold_fn: ThresholdFn = excalibr_adapter.tier_thresholds,
    *,
    unobservable: NDArray[np.bool_] | pl.Series | None = None,
) -> pl.DataFrame:
    """log LR, calibrated posterior and points (95% rule) for any scores in this stratum.

    - log LR and posterior: from the full fit, or with ``posterior_from: bootstrap_median`` the
      median over the bootstrap fits. One fit can land on a solution that caps the LR (v1.1
      sparse: the top component took 4.5% of the benign weight, so no score passed LR ~20).
    - Points: the 95% rule (``_rule_points``), made monotone with ``monotone_points``.
    - ``unobservable``: variants no evidence source can observe the mechanism of
      (``gap_rule.unobservable_variants``). They get no benign points: a small predicted effect
      is no evidence of benignity when the predictor cannot see the mechanism.
    """
    n = len(scores)
    if not result.evaluable or result.fit is None or result.prior is None:
        return pl.DataFrame(
            {
                "log_lr": [None] * n,
                "posterior": [None] * n,
                "points": [None] * n,
            },
            schema={"log_lr": pl.Float64, "posterior": pl.Float64, "points": pl.Int64},
        )
    scores = np.asarray(scores, dtype=float)
    log_lrs = _bootstrap_log_lr(result, scores)
    if config.posterior_from == "bootstrap_median" and result.bootstrap_fits:
        with warnings.catch_warnings():  # a score where every fit is undefined stays NaN
            warnings.simplefilter("ignore", RuntimeWarning)
            log_lr = np.nanmedian(log_lrs, axis=0)
    else:
        log_lr = result.fit.log_lr(scores)
    if config.monotone_points:
        del log_lrs  # (fits, n): free it before the rule runs again on the clamped scores
        if result.score_range is None:
            raise ValueError(
                f"{result.name}: monotone points need the calibration samples' score range, "
                "which this Layer 6 output predates; re-run Layer 6 (--reuse-fits is enough)"
            )
        points = monotone(
            lambda x: _rule_points(result, _bootstrap_log_lr(result, x), config, threshold_fn),
            scores,
            *result.score_range,
        )
    else:
        points = _rule_points(result, log_lrs, config, threshold_fn)
    if unobservable is not None:
        blind = np.asarray(unobservable, dtype=bool)
        if blind.shape != points.shape:
            raise ValueError(f"unobservable has {blind.shape[0]} rows for {points.shape[0]} scores")
        points = np.where(blind & (points < 0), 0, points)
    return pl.DataFrame(
        {
            "log_lr": np.asarray(log_lr, dtype=np.float64),
            "posterior": posterior(log_lr, result.prior),
            "points": points.astype(np.int64),
        }
    )


def score_ranges(
    result: StratumResult,
    config: CalibrationConfig,
    threshold_fn: ThresholdFn = excalibr_adapter.tier_thresholds,
    lo: float | None = None,
    hi: float | None = None,
    n_grid: int = 400,
) -> list[dict[str, float | int]]:
    """Score intervals per point value (95% rule) over a grid, for the report."""
    if not result.evaluable or result.fit is None:
        return []
    grid = np.linspace(lo if lo is not None else -10.0, hi if hi is not None else 10.0, n_grid)
    points = assign(result, grid, config, threshold_fn)["points"].to_numpy()
    ranges: list[dict[str, float | int]] = []
    start = 0
    for i in range(1, n_grid + 1):
        if i == n_grid or points[i] != points[start]:
            if points[start] != 0:
                ranges.append(
                    {
                        "points": int(points[start]),
                        "from": float(grid[start]),
                        "to": float(grid[i - 1]),
                    }
                )
            start = i
    return ranges
