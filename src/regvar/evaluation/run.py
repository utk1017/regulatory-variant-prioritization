"""Evaluation entry point: one table of metrics for regvar, baselines, ablations and checks."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

import polars as pl

from regvar.config import RunConfig
from regvar.evaluation import experiments, refits
from regvar.evaluation.baselines import baseline_scores
from regvar.evaluation.metrics import evaluation_group, reliability, score_metrics
from regvar.manifest import new_manifest, read_manifest, require_trustworthy, write_manifest
from regvar.paths import DataLayout
from regvar.sources import clinvar
from regvar.sources.raw import raw_file

KEYS = ["variant_key", "gene_id"]
LABELS = ["pathogenic", "benign"]


def labelled(variants: pl.DataFrame, scores: pl.DataFrame) -> pl.DataFrame:
    return (
        variants.filter(pl.col("label").is_in(LABELS))
        .join(scores, on=KEYS, how="left")
        .with_columns(group=evaluation_group())
    )


def write_evaluation(
    config: RunConfig, config_path: Path, progress: Callable[[str], None] | None = None
) -> tuple[Path, ...]:
    """``progress`` receives one line per stage (the model refits take hours)."""
    say = progress or (lambda _: None)
    layout = DataLayout(config.data_dir)
    run = {step: layout.run(config.run_id, step) for step in ("l4", "l5", "l6")}
    for step in ("l5", "l6"):
        require_trustworthy(read_manifest(run[step]), allow_degraded=config.allow_degraded)
    inputs = {
        "variants": run["l4"] / "variants.parquet",
        "measurements": run["l4"] / "measurements.parquet",
        "scores": run["l5"] / "scores.parquet",
        "effects": run["l5"] / "stage1_effects.parquet",
        "points": run["l5"] / "points.parquet",
        "calibration": run["l6"] / "calibration.parquet",
        "masking_summary": run["l6"] / "masking_summary.json",
    }
    ev = config.evaluation
    seed = config.seed
    metrics, notes = [], []
    out_dir = layout.run(config.run_id, "evaluate")

    # the refits come first, before this process loads anything (they share its memory cap):
    # each runs in its own process and is saved when done, so an interrupted run continues
    # where it stopped
    refit_dir = out_dir / "refits"
    model_inputs = {key: inputs[key] for key in ("variants", "measurements")}
    refitted: dict[str, pl.DataFrame] = {}
    reused_refits = 0
    for i, name in enumerate(ev.ablations, 1):
        if name == "fixed_prior":  # no refit: calibrated again below, in this process
            continue
        say(f"ablation {i}/{len(ev.ablations)}: {name} (refits Layer 5)")
        refitted[name], reused = refits.refit_table(
            "ablation", name, model_inputs, config, refit_dir
        )
        if reused:
            reused_refits += 1
            say("  saved result reused")
    shuffled = None
    if ev.label_shuffle:
        say("label shuffle (refits stage 2)")
        shuffled, reused = refits.refit_table(
            "label_shuffle",
            "within_gene",
            {key: inputs[key] for key in ("variants", "effects")},
            config,
            refit_dir,
        )
        if reused:
            reused_refits += 1
            say("  saved result reused")

    variants = pl.read_parquet(inputs["variants"])
    measurements = pl.read_parquet(inputs["measurements"])
    scores = pl.read_parquet(inputs["scores"])
    calibration = pl.read_parquet(inputs["calibration"])
    main = scores.select(*KEYS, "score").join(
        calibration.select(*KEYS, probability="posterior"), on=KEYS, how="left"
    )
    main_labelled = labelled(variants, main)
    say("metrics for regvar")
    metrics.append(score_metrics(main_labelled, "regvar", ev.n_bootstraps, seed, "probability"))

    say(f"baselines: {', '.join(ev.baselines)}")
    baselines, skipped = baseline_scores(
        ev.baselines,
        variants,
        measurements,
        pl.read_parquet(inputs["points"]),
        layout.run(config.run_for("regional"), "regional"),
    )
    notes += skipped
    for name, table in baselines.items():
        probability = "probability" if "probability" in table.columns else None
        metrics.append(
            score_metrics(
                labelled(variants, table), f"baseline:{name}", ev.n_bootstraps, seed, probability
            )
        )
    if "avi" in baselines:
        notes.append("baseline:avi is trained on allele-frequency labels: circular, shown flagged")

    say("ablation metrics")
    for name in ev.ablations:
        if name in refitted:
            table = refitted[name]
        else:
            table = experiments.ablation_scores(
                name, measurements, variants, scores, config.model, config.calibration, seed
            )
        metrics.append(
            score_metrics(
                labelled(variants, table), f"ablation:{name}", ev.n_bootstraps, seed, "probability"
            )
        )

    say("circularity checks")
    for name, subset in experiments.circularity_subsets(main_labelled).items():
        metrics.append(
            score_metrics(subset, f"robustness:{name}", ev.n_bootstraps, seed, "probability")
        )
    if shuffled is not None:
        frame = (
            variants.join(shuffled, on=KEYS)
            .filter(pl.col("shuffled_label").is_in(LABELS))
            .with_columns(label=pl.col("shuffled_label"), group=evaluation_group())
        )
        metrics.append(score_metrics(frame, "robustness:label_shuffle", ev.n_bootstraps, seed))

    if config.clinvar.holdout_release:
        say("temporal hold-out")
        holdout_vcf = raw_file(layout, "clinvar_holdout", "clinvar_holdout.vcf.gz")
        inputs["clinvar_holdout"] = holdout_vcf
        holdout = clinvar.parse(
            holdout_vcf,
            include_likely=config.variant_sets.include_likely,
            classified_only=True,
            min_review_stars=config.variant_sets.min_review_stars,
        )
        temporal = experiments.temporal_set(variants, holdout, scores).with_columns(
            group=evaluation_group()
        )
        metrics.append(
            score_metrics(temporal, "temporal:regvar", ev.n_bootstraps, seed, "probability")
        )
    else:
        notes.append("temporal hold-out skipped: clinvar.holdout_release is not set")

    table = pl.concat(metrics, how="diagonal_relaxed")
    curves = []
    for group in ("rich", "sparse"):
        part = main_labelled.filter(
            (pl.col("group") == group) & pl.col("probability").is_not_null()
        )
        if part.height:
            curves.append(
                reliability(
                    (part["label"] == "pathogenic").to_numpy(),
                    part["probability"].to_numpy(),
                    ev.reliability_bins,
                ).with_columns(group=pl.lit(group))
            )

    out_dir.mkdir(parents=True, exist_ok=True)
    outputs = {
        "metrics": out_dir / "metrics.parquet",
        "metrics_tsv": out_dir / "metrics.tsv",
        "reliability": out_dir / "reliability.parquet",
        "summary": out_dir / "summary.json",
    }
    table.write_parquet(outputs["metrics"])
    table.write_csv(outputs["metrics_tsv"], separator="\t")
    (pl.concat(curves) if curves else pl.DataFrame()).write_parquet(outputs["reliability"])
    masking = json.loads(inputs["masking_summary"].read_text(encoding="utf-8"))
    summary = {"notes": notes, "masking": masking}
    outputs["summary"].write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8", newline="\n"
    )

    manifest = new_manifest(
        "evaluate", config.run_id, config_path=config_path, inputs=inputs.values()
    )
    manifest.counts = {
        "metric_rows": table.height,
        "methods": table["method"].n_unique(),
        "refits_reused": reused_refits,
    }
    manifest.warnings = notes
    write_manifest(manifest, out_dir, outputs=outputs.values())
    return tuple(outputs.values())
