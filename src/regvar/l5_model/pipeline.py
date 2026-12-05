"""Run Layer 5 end to end, save its fitted parameters, and re-score variants from them.

Re-scoring keeps every fitted parameter and changes only which records a variant's effects are
inferred from. The masking experiment (lab evidence hidden, AlphaGenome filling in) and the
evidence ledger (one modality left out at a time) both use it, so their scores are directly
comparable with the main ones. Coded lab groups are regression-calibrated in both (v1.1,
``lab_calibration``), from the ruler saved with the fit.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from regvar.config import ModelConfig, Stage1Config
from regvar.l5_model import lab_calibration, stage1, stage2
from regvar.l5_model.options import ModelOptions
from regvar.l5_model.points import points_baseline

KEYS = ["variant_key", "gene_id"]


@dataclass
class ModelArtifacts:
    """Everything needed to score a variant again without refitting."""

    folds: dict[str, int]
    groups: tuple[str, ...]
    fold_params: list[dict[str, np.ndarray]]
    fits: dict[str, dict[str, np.ndarray]]
    conservation: stage2.ConservationScale
    # gene covariates exactly as fitted (all panel genes, standardised over them): gene_eps and
    # gamma index this table, so rescoring a subset of variants must reuse it
    genes: pl.DataFrame
    options: ModelOptions = field(default_factory=ModelOptions)
    # regression calibration of coded lab groups (v1.1): the groups and each coded variant's
    # AlphaGenome-only effect (the ruler); empty for v1 fits
    calibrated_groups: tuple[str, ...] = ()
    ruler: pl.DataFrame = field(default_factory=lab_calibration.empty_ruler)

    def save(self, directory: Path) -> tuple[Path, ...]:
        directory.mkdir(parents=True, exist_ok=True)
        stage1_path = directory / "stage1_params.npz"
        stage2_path = directory / "stage2_fits.npz"
        genes_path = directory / "stage2_genes.parquet"
        ruler_path = directory / "stage1_ruler.parquet"
        meta_path = directory / "model_meta.json"
        stage1_arrays: dict[str, Any] = {
            f"fold{k}/{site}": v for k, p in enumerate(self.fold_params) for site, v in p.items()
        }
        stage2_arrays: dict[str, Any] = {
            f"{gene}/{site}": v for gene, p in self.fits.items() for site, v in p.items()
        }
        np.savez_compressed(stage1_path, **stage1_arrays)
        np.savez_compressed(stage2_path, **stage2_arrays)
        self.genes.write_parquet(genes_path)
        self.ruler.write_parquet(ruler_path)
        meta = {
            "folds": self.folds,
            "groups": list(self.groups),
            "n_folds": len(self.fold_params),
            "conservation": {"mean": self.conservation.mean, "sd": self.conservation.sd},
            "options": self.options.__dict__,
            "calibrated_groups": list(self.calibrated_groups),
        }
        meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8", newline="\n")
        return stage1_path, stage2_path, genes_path, ruler_path, meta_path

    @classmethod
    def load(cls, directory: Path) -> ModelArtifacts:
        meta = json.loads((directory / "model_meta.json").read_text(encoding="utf-8"))
        fold_params: list[dict[str, np.ndarray]] = [{} for _ in range(meta["n_folds"])]
        with np.load(directory / "stage1_params.npz") as archive:
            for key in archive.files:
                fold, site = key.split("/", 1)
                fold_params[int(fold.removeprefix("fold"))][site] = archive[key]
        fits: dict[str, dict[str, np.ndarray]] = {}
        with np.load(directory / "stage2_fits.npz") as archive:
            for key in archive.files:
                gene, site = key.split("/", 1)
                fits.setdefault(gene, {})[site] = archive[key]
        ruler_path = directory / "stage1_ruler.parquet"  # absent for v1 fits
        return cls(
            folds={k: int(v) for k, v in meta["folds"].items()},
            groups=tuple(meta["groups"]),
            fold_params=fold_params,
            fits=fits,
            conservation=stage2.ConservationScale(**meta["conservation"]),
            genes=pl.read_parquet(directory / "stage2_genes.parquet"),
            options=ModelOptions(**meta["options"]),
            calibrated_groups=tuple(meta.get("calibrated_groups", ())),
            ruler=pl.read_parquet(ruler_path)
            if ruler_path.exists()
            else lab_calibration.empty_ruler(),
        )


@dataclass
class ModelOutputs:
    points: pl.DataFrame
    effects: pl.DataFrame
    predictions: pl.DataFrame
    draws: np.ndarray  # (n, draws), rows aligned with predictions
    artifacts: ModelArtifacts
    stage1_losses: list[np.ndarray]
    stage1_restart_losses: list[tuple[float, ...]]


def gene_table(variants: pl.DataFrame) -> pl.DataFrame:
    covariates, _ = stage2.gene_covariates(
        variants.select(
            "gene_id",
            "mechanism",
            "inheritance",
            "phaplo",
            "ptriplo",
            "loeuf",
            "hi_score",
            "ts_score",
        )
    )
    return covariates


def effects_for(
    measurements: pl.DataFrame,
    variants: pl.DataFrame,
    cross_effects: pl.DataFrame,
    options: ModelOptions,
) -> pl.DataFrame:
    counts = stage1.record_counts(measurements, options)
    effects = stage1.with_prior(cross_effects, variants.select(KEYS)).join(
        counts, on=KEYS, how="left"
    )
    return effects.with_columns(pl.col("^n_.*$").fill_null(0))


def infer_by_fold(
    records: pl.DataFrame,
    keys: pl.DataFrame,
    folds: dict[str, int],
    fold_params: list[dict[str, np.ndarray]],
    groups: tuple[str, ...],
    config: Stage1Config,
    options: ModelOptions,
    seed: int,
) -> pl.DataFrame:
    """Stage-1 effects of ``keys`` from ``records``, each with its own gene's fold parameters.

    Every record passed counts. Variants of genes outside the folds, or without records, are
    absent (callers add the prior).
    """
    fold = pl.col("gene_id").replace_strict(folds, default=-1, return_dtype=pl.Int64)
    tagged = records.join(keys.select(KEYS), on=KEYS, how="semi").with_columns(fold=fold)
    parts = []
    for k, params in enumerate(fold_params):
        data = stage1.prepare(tagged.filter(pl.col("fold") == k), groups, options)
        parts.append(stage1.infer_effects(data, params, config, seed + k))
    return pl.concat(parts) if parts else stage1.empty_effects()


def fit_ruler(
    measurements: pl.DataFrame,
    cross: stage1.CrossFit,
    groups: tuple[str, ...],
    config: Stage1Config,
    options: ModelOptions,
    seed: int,
) -> pl.DataFrame:
    """AlphaGenome-only effects of every variant with a result in a calibrated lab group."""
    codes = lab_calibration.coded(measurements, groups)
    if codes.is_empty():
        return lab_calibration.empty_ruler()
    records = lab_calibration.ruler_records(measurements, codes)
    effects = infer_by_fold(
        records, codes, cross.folds, cross.fold_params, cross.groups, config, options, seed
    )
    return lab_calibration.build_ruler(codes, effects)


def run_model(
    measurements: pl.DataFrame,
    variants: pl.DataFrame,
    config: ModelConfig,
    options: ModelOptions,
    seed: int,
) -> ModelOutputs:
    """Points baseline, cross-fitted stage 1 (with regression calibration of coded lab groups),
    leave-one-gene-out stage 2."""
    cross = stage1.cross_fit(
        measurements, variants["gene_id"].unique().to_list(), config.stage1, options, seed
    )
    calibrated = config.stage1.calibrated_lab_groups
    ruler = lab_calibration.empty_ruler()
    cross_effects = cross.effects
    if calibrated:
        ruler = fit_ruler(measurements, cross, calibrated, config.stage1, options, seed + 7919)
        cross_effects = lab_calibration.calibrate(
            cross_effects,
            measurements.filter(pl.col("scoring_use") & ~pl.col("training_only")),
            calibrated,
            ruler,
        )
    effects = effects_for(measurements, variants, cross_effects, options)
    table = variants.join(effects, on=KEYS)
    genes = gene_table(variants)
    gene_out = stage2.leave_one_gene_out(table, genes, config.stage2, options, seed)
    scale = stage2.ConservationScale.from_values(
        table.filter(stage2.training_mask(table))["phylop"]
    )
    artifacts = ModelArtifacts(
        cross.folds,
        cross.groups,
        cross.fold_params,
        gene_out.fits,
        scale,
        genes,
        options,
        calibrated,
        ruler,
    )
    return ModelOutputs(
        points_baseline(variants, measurements, config.points),
        effects,
        gene_out.predictions,
        gene_out.draws,
        artifacts,
        cross.losses,
        cross.restart_losses,
    )


def rescore(
    records: pl.DataFrame,
    variants: pl.DataFrame,
    artifacts: ModelArtifacts,
    config: ModelConfig,
    seed: int,
) -> tuple[pl.DataFrame, np.ndarray]:
    """Score ``variants`` again from ``records`` (their full record set for this scenario).

    Effects are inferred with each variant's own fold parameters; pathogenicity uses the
    stage-2 fit that never saw its gene. Returns (predictions, draws) like ``run_model``.
    """
    options = artifacts.options
    inferred = infer_by_fold(
        records,
        variants,
        artifacts.folds,
        artifacts.fold_params,
        artifacts.groups,
        config.stage1,
        options,
        seed,
    )
    if artifacts.calibrated_groups:
        inferred = lab_calibration.calibrate(
            inferred,
            records.join(variants.select(KEYS), on=KEYS, how="semi"),
            artifacts.calibrated_groups,
            artifacts.ruler,
        )
    effects = stage1.with_prior(inferred, variants.select(KEYS))
    table = variants.join(effects, on=KEYS)
    genes = artifacts.genes  # as fitted, not recomputed from this subset
    predictions, draws = [], []
    for (gene,), rows in table.group_by("gene_id", maintain_order=True):
        fit = artifacts.fits.get(str(gene), artifacts.fits["full"])
        pred, pred_draws = stage2.predict(
            fit,
            stage2.prepare(rows, genes, artifacts.conservation),
            options,
            config.stage2.draws,
            seed,
        )
        predictions.append(pred)
        draws.append(pred_draws)
    if not predictions:
        return stage2.predict(
            artifacts.fits["full"],
            stage2.prepare(table, genes, artifacts.conservation),
            options,
            config.stage2.draws,
            seed,
        )
    return pl.concat(predictions), np.concatenate(draws, axis=0)


def global_summary(artifacts: ModelArtifacts) -> dict[str, object]:
    """Readable summaries: stage-1 parameters averaged over folds; stage-2 full-fit posteriors."""
    stage1_mean = {
        site: np.mean([p[site] for p in artifacts.fold_params], axis=0).round(4).tolist()
        for site in artifacts.fold_params[0]
        if site != "corr_chol"
    }
    corr = [float(p["corr_chol"][1, 0]) for p in artifacts.fold_params]
    full = artifacts.fits["full"]
    beta = full["beta"]
    return {
        "stage1": {
            "groups": list(artifacts.groups),
            "activity_expression_correlation_by_fold": corr,
            **stage1_mean,
        },
        "stage2_full_fit": {
            "beta_names": [
                "activity (disease direction)",
                "expression (disease direction)",
                "splicing",
                "conservation",
            ],
            "beta_mean": beta.mean(axis=0).round(4).tolist(),
            "beta_q025": np.quantile(beta, 0.025, axis=0).round(4).tolist(),
            "beta_q975": np.quantile(beta, 0.975, axis=0).round(4).tolist(),
            "tau_gene_mean": float(full["tau_gene"].mean()),
            "mu_mean": float(full["mu"].mean()),
        },
        "lab_calibration": {
            "groups": list(artifacts.calibrated_groups),
            "ruler": lab_calibration.summary(artifacts.ruler),
        },
    }
