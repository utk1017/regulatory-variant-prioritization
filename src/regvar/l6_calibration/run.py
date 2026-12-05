"""Layer 6 entry point: per-stratum calibration, then the masking experiment."""

from __future__ import annotations

import gzip
import json
from pathlib import Path

import numpy as np
import polars as pl

from regvar.config import CalibrationConfig, RunConfig
from regvar.l4_measurement import gap_rule
from regvar.l5_model.pipeline import ModelArtifacts
from regvar.l6_calibration import excalibr_adapter
from regvar.l6_calibration.calibrate import (
    FitFn,
    SavedFits,
    StratumResult,
    assign,
    calibrate_stratum,
    sample_index,
    score_ranges,
)
from regvar.l6_calibration.masking import run_masking
from regvar.l6_calibration.mixture import MixtureFit, strength
from regvar.manifest import new_manifest, read_manifest, require_trustworthy, write_manifest
from regvar.paths import DataLayout

KEYS = ["variant_key", "gene_id"]
STRATA = ("rich", "sparse")
OUT_OF_SCOPE = "out_of_scope"


def calibrate_all(
    table: pl.DataFrame,
    config: CalibrationConfig,
    seed: int,
    fit_fn: FitFn = excalibr_adapter.fit_mixture,
    *,
    bootstrap: bool = True,
    saved: dict[str, SavedFits] | None = None,
) -> tuple[pl.DataFrame, dict[str, StratumResult]]:
    """Calibrate each stratum of in-scope variants; out-of-scope genes stay uncalibrated.

    ``bootstrap=False`` skips the bootstrap fits (posteriors unchanged; points not 95%-ruled).
    ``saved``: reuse an earlier run's fits (``load_saved_fits``) instead of refitting.

    ``table``: Layer 4 variant table joined with Layer 5 scores (``score``). Rows are sorted
    first, so bootstrap resamples do not depend on input row order. With a
    ``mechanism_unobservable`` column (``gap_rule.flag_unobservable``), those variants get no
    benign points.
    """
    table = table.sort(KEYS)
    results: dict[str, StratumResult] = {}
    parts = []
    for i, name in enumerate(STRATA):
        rows = table.filter(pl.col("in_scope").fill_null(False) & (pl.col("stratum") == name))
        scores = rows["score"].to_numpy().astype(float)
        if saved is not None and name not in saved:
            raise ValueError(f"no saved fits for stratum {name}; run without reusing fits")
        results[name] = calibrate_stratum(
            name,
            scores,
            sample_index(rows),
            config,
            seed + 1000 * i,
            fit_fn,
            bootstrap=bootstrap,
            saved=None if saved is None else saved[name],
        )
        assigned = assign(
            results[name],
            scores,
            config,
            unobservable=rows["mechanism_unobservable"]
            if "mechanism_unobservable" in rows.columns
            else None,
        )
        parts.append(
            rows.select(*KEYS, "score").with_columns(assigned, calibration_group=pl.lit(name))
        )
    outside = table.filter(~pl.col("in_scope").fill_null(False)).select(*KEYS, "score")
    parts.append(
        outside.with_columns(
            log_lr=pl.lit(None, pl.Float64),
            posterior=pl.lit(None, pl.Float64),
            points=pl.lit(None, pl.Int64),
            calibration_group=pl.lit(OUT_OF_SCOPE),
        )
    )
    calibrated = pl.concat(parts, how="vertical_relaxed")
    evaluable = {name: result.evaluable for name, result in results.items()}
    labels = [
        strength(p)
        if evaluable.get(g, False)
        else ("out_of_scope" if g == OUT_OF_SCOPE else "not_evaluable")
        for p, g in calibrated.select("points", "calibration_group").rows()
    ]
    return calibrated.with_columns(strength=pl.Series(labels, dtype=pl.Utf8)), results


def save_bootstraps(path: Path, results: dict[str, StratumResult]) -> None:
    payload = {
        name: {
            "settings": result.settings,
            "index": result.bootstrap_index,
            "priors": result.bootstrap_priors,
            "estimated_priors": result.bootstrap_estimated_priors,
            "fits": [fit.to_dict() for fit in result.bootstrap_fits],
        }
        for name, result in results.items()
    }
    with gzip.open(path, "wt", encoding="utf-8") as handle:
        json.dump(payload, handle)


def load_results(directory: Path) -> dict[str, StratumResult]:
    """Rebuild each stratum's fitted calibration from strata.json and the bootstrap fits."""
    strata = json.loads((directory / "strata.json").read_text(encoding="utf-8"))
    with gzip.open(directory / "bootstrap_fits.json.gz", "rt", encoding="utf-8") as handle:
        boots = json.load(handle)
    results = {}
    for name, info in strata.items():
        result = StratumResult(name, info["evaluable"], info["counts"], note=info.get("note", ""))
        if info["evaluable"]:
            boot = boots[name]
            result.fit = MixtureFit.from_dict(info["mixture"])
            result.prior = info["prior"]
            result.prior_source = info["prior_source"]
            result.estimated_prior = info["estimated_prior"]
            result.bootstrap_fits = [MixtureFit.from_dict(f) for f in boot["fits"]]
            result.bootstrap_priors = boot["priors"]
            result.bootstrap_index = boot["index"]
            result.bootstrap_estimated_priors = boot["estimated_priors"]
            result.settings = boot["settings"]
            if info.get("score_range") is not None:
                low, high = info["score_range"]
                result.score_range = (float(low), float(high))
        results[name] = result
    return results


def load_saved_fits(directory: Path) -> dict[str, SavedFits]:
    """An earlier run's mixture fits per stratum, for ``calibrate_all(saved=...)``."""
    return {
        name: SavedFits(
            result.fit,
            dict(zip(result.bootstrap_index, result.bootstrap_fits, strict=True)),
            result.settings,
        )
        for name, result in load_results(directory).items()
    }


def write_calibration(
    config: RunConfig, config_path: Path, *, reuse_fits: bool = False
) -> tuple[Path, ...]:
    """Calibrate, write the outputs and run the masking experiment.

    ``reuse_fits``: take the mixture fits from this run's existing Layer 6 output instead of
    refitting (hours). Allowed only if the scores and fit settings are unchanged (checked); use
    it after changing only the prior or the point rule.
    """
    layout = DataLayout(config.data_dir)
    run = {step: layout.run(config.run_id, step) for step in ("l4", "l5")}
    require_trustworthy(read_manifest(run["l5"]), allow_degraded=config.allow_degraded)
    inputs = {
        "variants": run["l4"] / "variants.parquet",
        "measurements": run["l4"] / "measurements.parquet",
        "scores": run["l5"] / "scores.parquet",
        "stage1_params": run["l5"] / "stage1_params.npz",
        "stage2_fits": run["l5"] / "stage2_fits.npz",
    }
    unobservable = gap_rule.load_configured(config.curated)
    if config.curated.unobservable_assays is not None:
        inputs["unobservable_assays"] = config.curated.unobservable_assays
    measurements = pl.read_parquet(inputs["measurements"])
    variants = gap_rule.flag_unobservable(
        pl.read_parquet(inputs["variants"]), measurements, unobservable
    )
    scores = pl.read_parquet(inputs["scores"])
    table = variants.join(scores.select(*KEYS, "score"), on=KEYS)
    out_dir = layout.run(config.run_id, "l6")
    saved = load_saved_fits(out_dir) if reuse_fits else None
    calibrated, results = calibrate_all(table, config.calibration, config.seed, saved=saved)

    out_dir.mkdir(parents=True, exist_ok=True)
    outputs = {
        "calibration": out_dir / "calibration.parquet",
        "strata": out_dir / "strata.json",
        "bootstraps": out_dir / "bootstrap_fits.json.gz",
        "masking": out_dir / "masking.parquet",
        "masking_summary": out_dir / "masking_summary.json",
    }
    calibrated.write_parquet(outputs["calibration"])
    lo, hi = float(np.nanmin(table["score"])), float(np.nanmax(table["score"]))
    strata = {
        name: result.summary()
        | {"score_ranges": score_ranges(result, config.calibration, lo=lo, hi=hi)}
        for name, result in results.items()
    }
    outputs["strata"].write_text(
        json.dumps(strata, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    save_bootstraps(outputs["bootstraps"], results)

    masked, summary = run_masking(
        measurements,
        variants,
        scores,
        ModelArtifacts.load(run["l5"]),
        results["rich"],
        config.model,
        config.calibration,
        config.seed,
    )
    masked.write_parquet(outputs["masking"])
    outputs["masking_summary"].write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8", newline="\n"
    )

    manifest = new_manifest("l6", config.run_id, config_path=config_path, inputs=inputs.values())
    manifest.counts = {
        **{f"{name}:evaluable": int(r.evaluable) for name, r in results.items()},
        **{f"{name}:{k}": v for name, r in results.items() for k, v in r.counts.items()},
        **{
            f"strength:{s}": n
            for s, n in calibrated.group_by("strength").len().sort("strength").rows()
        },
    }
    manifest.counts["unobservable_variants"] = int(variants["mechanism_unobservable"].sum())
    manifest.warnings = [f"{name}: {r.note}" for name, r in results.items() if r.note]
    if reuse_fits:
        manifest.warnings.append("mixture fits reused from the previous Layer 6 output")
    write_manifest(manifest, out_dir, outputs=outputs.values())
    return tuple(outputs.values())
