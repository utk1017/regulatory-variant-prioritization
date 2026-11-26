"""Layer 7 entry point: variant table, JSON, VCF, HTML report and model card."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import polars as pl

from regvar.config import RunConfig
from regvar.l5_model.pipeline import ModelArtifacts
from regvar.l5_model.run import load_draws
from regvar.l6_calibration.run import load_results
from regvar.l7_report import ledger as ledger_mod
from regvar.l7_report import outputs, provenance, report
from regvar.manifest import new_manifest, read_manifest, require_trustworthy, write_manifest
from regvar.paths import DataLayout

KEYS = ["variant_key", "gene_id"]


def ranks(
    variants: pl.DataFrame,
    scores: pl.DataFrame,
    draw_keys: pl.DataFrame,
    draws: np.ndarray,
    ks: tuple[int, ...],
) -> pl.DataFrame:
    """Rank of in-scope VUS by posterior mean, and P(top k) over posterior draws."""
    candidates = (
        variants.filter(pl.col("is_vus").fill_null(False) & pl.col("in_scope").fill_null(False))
        .select(KEYS)
        .join(scores.select(*KEYS, "p_mean"), on=KEYS)
        .sort("p_mean", descending=True)
        .with_row_index("rank", offset=1)
    )
    index = draw_keys.with_row_index("_row")
    rows = candidates.join(index, on=KEYS, how="left")["_row"].to_numpy()
    probs = (
        ledger_mod.top_k_probability(draws[rows], ks) if len(rows) else {k: np.zeros(0) for k in ks}
    )
    return candidates.select(*KEYS, pl.col("rank").cast(pl.Int64)).with_columns(
        **{f"p_top{k}": pl.Series(v.astype(float)) for k, v in probs.items()}
    )


def case_studies(table: pl.DataFrame) -> list[tuple[str, dict[str, object]]]:
    """HBB and LDLR promoter pathogenic variants, and the top evidence-sparse VUS."""
    picks = []
    for gene in ("HBB", "LDLR"):
        rows = table.filter(
            (pl.col("gene_symbol") == gene)
            & (pl.col("region_class") == "promoter")
            & (pl.col("label") == "pathogenic")
        ).sort("p_mean", descending=True, nulls_last=True)
        if rows.height:
            picks.append((f"{gene} promoter (ClinVar pathogenic)", rows.row(0, named=True)))
    sparse = table.filter(pl.col("rank").is_not_null() & (pl.col("stratum") == "sparse")).sort(
        "rank"
    )
    if sparse.height:
        picks.append(("Top evidence-sparse VUS", sparse.row(0, named=True)))
    return picks


def write_report(config: RunConfig, config_path: Path) -> tuple[Path, ...]:
    layout = DataLayout(config.data_dir)
    run = {
        s: layout.run(config.run_id, s) for s in ("l1", "l2", "l3", "l4", "l5", "l6", "evaluate")
    }
    for step in ("l5", "l6"):
        require_trustworthy(read_manifest(run[step]), allow_degraded=config.allow_degraded)
    inputs = {
        "availability": run["l2"] / "availability.parquet",
        "evidence": run["l2"] / "evidence_relevance.parquet",
        "variants": run["l4"] / "variants.parquet",
        "measurements": run["l4"] / "measurements.parquet",
        "scores": run["l5"] / "scores.parquet",
        "effects": run["l5"] / "stage1_effects.parquet",
        "points": run["l5"] / "points.parquet",
        "draws": run["l5"] / "posterior_draws.npz",
        "calibration": run["l6"] / "calibration.parquet",
        "strata": run["l6"] / "strata.json",
    }
    variants = pl.read_parquet(inputs["variants"])
    measurements = pl.read_parquet(inputs["measurements"])
    scores = pl.read_parquet(inputs["scores"])
    effects = pl.read_parquet(inputs["effects"])
    calibration = pl.read_parquet(inputs["calibration"])
    out = config.output

    icon_table = provenance.icons(pl.read_parquet(inputs["availability"]), measurements, variants)
    flag_table = provenance.flags(
        variants, measurements, pl.read_parquet(inputs["evidence"]), calibration
    )
    draw_keys, draws = load_draws(inputs["draws"])
    rank_table = ranks(variants, scores, draw_keys, draws, out.top_k)
    base = outputs.variant_table(
        variants,
        effects,
        scores,
        calibration,
        pl.read_parquet(inputs["points"]),
        [provenance.icon_strings(icon_table), flag_table, rank_table],
    )
    cases = case_studies(base)
    scope = (
        variants.filter(pl.col("is_vus").fill_null(False))
        if out.ledger_scope == "vus"
        else variants
    )
    case_keys = pl.DataFrame(
        [{k: c[k] for k in KEYS} for _, c in cases], schema={k: pl.Utf8 for k in KEYS}
    )
    ledger_variants = variants.join(
        pl.concat([scope.select(KEYS), case_keys]).unique(), on=KEYS, how="semi"
    )
    ledger = ledger_mod.evidence_ledger(
        measurements,
        ledger_variants,
        calibration,
        ModelArtifacts.load(run["l5"]),
        load_results(run["l6"]),
        config.model,
        config.calibration,
        config.seed,
    )
    table = base.join(ledger_mod.measured_share(ledger), on=KEYS, how="left")

    out_dir = layout.run(config.run_id, "l7")
    (out_dir / "report").mkdir(parents=True, exist_ok=True)
    paths = {
        "variants": out_dir / "variants.parquet",
        "variants_tsv": out_dir / "variants.tsv",
        "provenance": out_dir / "provenance.parquet",
        "ledger": out_dir / "ledger.parquet",
        "jsonl": out_dir / "variants.jsonl",
        "vcf": out_dir / f"regvar_{config.run_id}.vcf",
        "report": out_dir / "report" / "index.html",
        "model_card": out_dir / "report" / "model_card.html",
    }
    table.write_parquet(paths["variants"])
    table.write_csv(paths["variants_tsv"], separator="\t")
    icon_table.write_parquet(paths["provenance"])
    ledger.write_parquet(paths["ledger"])
    outputs.write_jsonl(table, icon_table, ledger, paths["jsonl"])
    outputs.write_vcf(table, paths["vcf"], config.run_id)

    metrics = summary = None
    if (run["evaluate"] / "metrics.parquet").exists():
        metrics = pl.read_parquet(run["evaluate"] / "metrics.parquet")
        summary = json.loads((run["evaluate"] / "summary.json").read_text(encoding="utf-8"))
    strata = json.loads(inputs["strata"].read_text(encoding="utf-8"))
    counts = (
        table.with_columns(
            group=pl.when(pl.col("in_scope").fill_null(False))
            .then(pl.col("stratum"))
            .otherwise(pl.lit("out_of_scope"))
        )
        .group_by("group")
        .agg(
            variants=pl.len(),
            pathogenic=(pl.col("label") == "pathogenic").sum(),
            benign=(pl.col("label") == "benign").sum(),
            vus=pl.col("is_vus").sum(),
        )
        .sort("group")
    )
    l5_manifest = read_manifest(run["l5"])
    sources = {**read_manifest(run["l1"]).sources, **read_manifest(run["l3"]).sources}
    common = {
        "run_id": config.run_id,
        "created": f"{datetime.now(UTC):%Y-%m-%d %H:%M} UTC",
        "code_sha": l5_manifest.code_sha256,
    }
    main_metrics = (
        metrics.filter(
            pl.col("method").str.starts_with("regvar")
            | pl.col("method").str.starts_with("baseline:")
        )
        if metrics is not None
        else None
    )
    ledger_by_key = (
        {(k, g): rows.to_dicts() for (k, g), rows in ledger.group_by(KEYS)}
        if not ledger.is_empty()
        else {}
    )
    report.render_report(
        paths["report"],
        common
        | {
            "counts": counts.to_dicts(),
            "strata": list(strata.values()),
            "metrics": report.records(main_metrics)
            + report.records(
                metrics.filter(
                    ~pl.col("method").str.starts_with("regvar")
                    & ~pl.col("method").str.starts_with("baseline:")
                )
                if metrics is not None
                else None
            ),
            "notes": (summary or {}).get("notes", []),
            "masking": (summary or {}).get("masking"),
            "top": table.filter(pl.col("rank").is_not_null())
            .sort("rank")
            .head(out.report_top_n)
            .to_dicts(),
            "topk": list(out.top_k),
            "cases": [
                {
                    "title": title,
                    "v": v,
                    "ledger": ledger_by_key.get((v["variant_key"], v["gene_id"]), []),
                }
                for title, v in cases
            ],
        },
    )
    report.render_model_card(
        paths["model_card"],
        common
        | {
            "sources": sorted(sources.items()),
            "data_summary": (
                f"{table.height} variant-gene pairs in {table['gene_id'].n_unique()} genes; "
                f"{int((table['label'] == 'pathogenic').sum())} pathogenic and "
                f"{int((table['label'] == 'benign').sum())} benign ClinVar labels."
            ),
            "metrics": report.records(
                metrics.filter(pl.col("method") == "regvar") if metrics is not None else None
            ),
            "comparison": report.records(
                metrics.filter(
                    (pl.col("group") == "in_scope")
                    & (
                        pl.col("method").str.starts_with("baseline:")
                        | (pl.col("method") == "regvar")
                    )
                    & pl.col("auroc").is_not_null()
                ).sort("auroc", descending=True)
                if metrics is not None
                else None
            ),
        },
    )

    manifest = new_manifest("l7", config.run_id, config_path=config_path, inputs=inputs.values())
    manifest.counts = {
        "variants": table.height,
        "ranked_vus": int(table["rank"].is_not_null().sum()),
        "ledger_rows": ledger.height,
    }
    if metrics is None:
        manifest.warnings.append("evaluation not run: report has no metrics")
    write_manifest(manifest, out_dir, outputs=paths.values())
    return tuple(paths.values())
