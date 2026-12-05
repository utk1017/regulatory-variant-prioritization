"""Layer 5 entry point."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import polars as pl

from regvar.config import RunConfig
from regvar.l5_model import stage1
from regvar.l5_model.options import ModelOptions
from regvar.l5_model.pipeline import global_summary, run_model
from regvar.manifest import new_manifest, read_manifest, require_trustworthy, write_manifest
from regvar.paths import DataLayout


def save_draws(path: Path, predictions: pl.DataFrame, draws: np.ndarray) -> None:
    np.savez_compressed(
        path,
        variant_key=predictions["variant_key"].to_numpy().astype(str),
        gene_id=predictions["gene_id"].to_numpy().astype(str),
        p=draws.astype(np.float32),
    )


def load_draws(path: Path) -> tuple[pl.DataFrame, np.ndarray]:
    with np.load(path) as archive:
        keys = pl.DataFrame({"variant_key": archive["variant_key"], "gene_id": archive["gene_id"]})
        return keys, archive["p"]


def write_model(config: RunConfig, config_path: Path) -> tuple[Path, ...]:
    layout = DataLayout(config.data_dir)
    l4_dir = layout.run(config.run_id, "l4")
    require_trustworthy(read_manifest(l4_dir), allow_degraded=config.allow_degraded)
    inputs = {
        "measurements": l4_dir / "measurements.parquet",
        "variants": l4_dir / "variants.parquet",
    }
    outputs_model = run_model(
        pl.read_parquet(inputs["measurements"]),
        pl.read_parquet(inputs["variants"]),
        config.model,
        ModelOptions(),
        config.seed,
    )
    out_dir = layout.run(config.run_id, "l5")
    out_dir.mkdir(parents=True, exist_ok=True)
    outputs = {
        "points": out_dir / "points.parquet",
        "effects": out_dir / "stage1_effects.parquet",
        "scores": out_dir / "scores.parquet",
        "draws": out_dir / "posterior_draws.npz",
        "summary": out_dir / "model_summary.json",
    }
    outputs_model.points.write_parquet(outputs["points"])
    outputs_model.effects.write_parquet(outputs["effects"])
    outputs_model.predictions.write_parquet(outputs["scores"])
    save_draws(outputs["draws"], outputs_model.predictions, outputs_model.draws)
    artifact_paths = outputs_model.artifacts.save(out_dir)
    summary = global_summary(outputs_model.artifacts) | {
        "stage1_final_loss_by_fold": [
            stage1.final_loss(loss) for loss in outputs_model.stage1_losses
        ],
        "stage1_restart_losses_by_fold": [
            list(losses) for losses in outputs_model.stage1_restart_losses
        ],
    }
    outputs["summary"].write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8", newline="\n"
    )

    manifest = new_manifest("l5", config.run_id, config_path=config_path, inputs=inputs.values())
    predictions = outputs_model.predictions
    manifest.counts = {
        "variants_scored": predictions.height,
        "stage2_fits": len(outputs_model.artifacts.fits),
        "logo_scored": int(predictions["fit"].str.starts_with("logo:").sum()),
        "lab_calibrated_variants": int(
            outputs_model.effects["calibrated_latents"].is_not_null().sum()
        )
        if "calibrated_latents" in outputs_model.effects.columns
        else 0,
    }
    write_manifest(manifest, out_dir, outputs=[*outputs.values(), *artifact_paths])
    return tuple(outputs.values())
