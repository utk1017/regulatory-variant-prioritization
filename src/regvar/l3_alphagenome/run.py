"""Layer 3 entry points: plan (needs the condition list), score (network), records (offline)."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import polars as pl

from regvar.config import RunConfig
from regvar.l0_intake.panel import load_disease_tissue, load_panel
from regvar.l0_intake.run import MANE_GFF
from regvar.l3_alphagenome import conditions as cond
from regvar.l3_alphagenome import plan, records
from regvar.l3_alphagenome.cache import CallStatus, ScoreCache
from regvar.l3_alphagenome.client import AlphaGenomeScorer
from regvar.l3_alphagenome.scoring import Retry, RunSummary, run_calls
from regvar.l3_alphagenome.windows import SEQUENCE_LENGTHS
from regvar.manifest import (
    DataQuality,
    new_manifest,
    read_manifest,
    require_trustworthy,
    write_manifest,
)
from regvar.ontology import Ontology
from regvar.paths import DataLayout
from regvar.rules import validate_evidence
from regvar.sources import gtex, mane
from regvar.sources.raw import raw_file

GTEX_TPM = "GTEx_Analysis_v10_RNASeQCv2.4.2_gene_median_tpm.gct.gz"

SUPPORTED_FILE = "supported_conditions.parquet"


def model_dir(config: RunConfig) -> Path:
    ag = config.alphagenome
    tag = f"alphagenome2-{ag.model_version.lower()}-{ag.sequence_length.lower()}"
    return DataLayout(config.data_dir).cache("alphagenome") / tag


def _scorer(config: RunConfig) -> AlphaGenomeScorer:
    from regvar.l3_alphagenome.client import load_api_key

    return AlphaGenomeScorer(load_api_key(), config.alphagenome.model_version)


def supported_conditions(config: RunConfig) -> pl.DataFrame:
    """AlphaGenome's condition list, fetched once per model and cached."""
    path = model_dir(config) / SUPPORTED_FILE
    if not path.exists():
        from regvar.l3_alphagenome.client import sdk_version

        table = _scorer(config).supported_conditions()
        path.parent.mkdir(parents=True, exist_ok=True)
        table.write_parquet(path)
        info = {"sdk_version": sdk_version(), "fetched_utc": datetime.now(UTC).isoformat()}
        path.with_suffix(".json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    return pl.read_parquet(path)


def write_plan(config: RunConfig, config_path: Path) -> tuple[Path, ...]:
    layout = DataLayout(config.data_dir)
    l2_dir = layout.run(config.run_id, "l2")
    require_trustworthy(read_manifest(l2_dir), allow_degraded=config.allow_degraded)
    supported = supported_conditions(config)
    inputs = {
        "queues": l2_dir / "alphagenome_queues.parquet",
        "evidence": l2_dir / "evidence_relevance.parquet",
        "variants": layout.run(config.run_id, "l0") / "variants.parquet",
        "panel_regions": layout.run(config.run_id, "l0") / "panel_regions.parquet",
        "panel": config.curated.panel,
        "disease_tissue": config.curated.disease_tissue,
        "context_map": config.curated.context_map,
        "alphagenome_conditions": config.curated.alphagenome_conditions,
        "supported_conditions": model_dir(config) / SUPPORTED_FILE,
        "uberon": raw_file(layout, "uberon", "uberon-basic.obo"),
        "cell_ontology": raw_file(layout, "cell_ontology", "cl-basic.obo"),
        "mane": raw_file(layout, "mane", MANE_GFF),
        "gtex_tpm": raw_file(layout, "gtex_tpm", GTEX_TPM),
        "gtex_tissues": raw_file(layout, "gtex_tpm", "gtex_v10_tissues.json"),
        "training_variants": layout.run(config.run_id, "l1") / "training_variants.parquet",
        "training_evidence": layout.run(config.run_id, "l1") / "training_evidence.parquet",
    }
    panel = load_panel(inputs["panel"])
    training_variants = pl.read_parquet(inputs["training_variants"])
    training_evidence = pl.read_parquet(inputs["training_evidence"])
    gene_contexts = panel.select("gene_id", "disease_id").join(
        load_disease_tissue(inputs["disease_tissue"], panel), on="disease_id"
    )
    context_map = pl.read_csv(inputs["context_map"], separator="\t", infer_schema_length=0)
    lab = pl.concat(
        [
            plan.lab_contexts(pl.read_parquet(inputs["evidence"])),
            plan.lab_contexts(training_evidence),
        ]
    )
    lab_curies = context_map.select(
        "context_curie", ag=pl.col("alphagenome_ontology_curie").replace("", None)
    ).unique("context_curie")
    needed = set(gene_contexts["context_curie"]) | set(
        lab.join(lab_curies, on="context_curie", how="left")
        .select(pl.coalesce("ag", "context_curie"))
        .to_series()
    )
    curated = cond.load_curated(inputs["alphagenome_conditions"], supported)
    matched = cond.match(needed, supported, curated)
    ontology = Ontology.from_files(inputs["uberon"], inputs["cell_ontology"])
    expression = gtex.parse_median_tpm(inputs["gtex_tpm"], set(panel["gene_id"])).join(
        gtex.parse_tissues(inputs["gtex_tissues"]).select("tissue_id", "uberon"), on="tissue_id"
    )
    fallback = cond.splicing_fallback(gene_contexts, matched, supported, ontology, expression)
    queues = pl.concat(
        [pl.read_parquet(inputs["queues"]), plan.training_queue(training_evidence)],
        how="vertical_relaxed",
    )
    planned = plan.requests(
        queues,
        gene_contexts,
        lab,
        matched,
        context_map,
        supported,
        fallback,
        include_secondary=config.alphagenome.include_secondary,
    )
    transcripts, _ = mane.parse_gff(inputs["mane"])
    panel_spans = (
        pl.read_parquet(inputs["panel_regions"])
        .filter(pl.col("kind") == "window")
        .join(transcripts.select("gene_id", "tss"), on="gene_id", how="left")
        .select("gene_id", "start", "end", "tss")
    )
    training_spans = transcripts.select("gene_id", "start", "end", "tss").join(
        panel_spans.select("gene_id"), on="gene_id", how="anti"
    )
    variant_columns = ["variant_key", "gene_id", "chrom", "pos", "ref", "alt"]
    placed = plan.windows(
        pl.concat(
            [
                pl.read_parquet(inputs["variants"]).select(variant_columns),
                training_variants.select(variant_columns),
            ]
        ),
        pl.concat([panel_spans, training_spans]),
        SEQUENCE_LENGTHS[config.alphagenome.sequence_length],
        config.alphagenome.edge_margin_bp,
    )
    planned, unique_calls = plan.calls(planned, placed)

    out_dir = layout.run(config.run_id, "l3")
    out_dir.mkdir(parents=True, exist_ok=True)
    outputs = {
        "conditions": out_dir / "conditions.tsv",
        "splicing_fallback": out_dir / "splicing_fallback.tsv",
        "requests": out_dir / "requests.parquet",
        "calls": out_dir / "calls.parquet",
    }
    labels = supported.select("condition", condition_label="biosample_name")
    matched.join(labels, on="condition", how="left").write_csv(
        outputs["conditions"], separator="\t"
    )
    fallback.write_csv(outputs["splicing_fallback"], separator="\t")
    planned.write_parquet(outputs["requests"])
    unique_calls.write_parquet(outputs["calls"])

    manifest = new_manifest(
        "l3_plan", config.run_id, config_path=config_path, inputs=inputs.values()
    )
    manifest.counts = {
        "calls": unique_calls.height,
        "requests": planned.height,
        **{
            f"calls:priority{p}": n
            for p, n in unique_calls.group_by("priority").len().sort("priority").rows()
        },
        **{
            f"unscored:{reason}": n
            for reason, n in planned.group_by("unscored").len().rows()
            if reason is not None
        },
        "contexts_unmatched": int((matched["how"] == "unmatched").sum()),
        "training_variants": training_variants.height,
    }
    unmatched = matched.filter(pl.col("how") == "unmatched")["context_curie"].to_list()
    if unmatched:
        manifest.warnings.append(f"contexts without an AlphaGenome condition: {unmatched}")
    write_manifest(manifest, out_dir / "plan", outputs=outputs.values())
    return tuple(outputs.values())


def score(config: RunConfig, *, limit: int | None = None, workers: int | None = None) -> RunSummary:
    """Score the planned calls not yet cached. Safe to interrupt and re-run."""
    from regvar.l3_alphagenome.client import is_transient, scrub, sdk_version

    calls_path = DataLayout(config.data_dir).run(config.run_id, "l3") / "calls.parquet"
    ag = config.alphagenome
    return run_calls(
        pl.read_parquet(calls_path),
        ScoreCache(model_dir(config)),
        _scorer(config),
        sdk_version=sdk_version(),
        workers=workers or ag.workers,
        batch_size=ag.batch_size,
        retry=Retry(max_attempts=ag.max_attempts),
        is_transient=is_transient,
        scrub=scrub,
        limit=limit,
    )


def write_records(config: RunConfig, config_path: Path) -> Path:
    layout = DataLayout(config.data_dir)
    out_dir = layout.run(config.run_id, "l3")
    inputs = {"requests": out_dir / "requests.parquet", "calls": out_dir / "calls.parquet"}
    planned = pl.read_parquet(inputs["requests"])
    calls = pl.read_parquet(inputs["calls"])
    cache = ScoreCache(model_dir(config))
    cache_calls = cache.calls().join(calls.select(plan.CALL_KEYS), on=plan.CALL_KEYS, how="semi")
    done = cache_calls.filter(pl.col("status") == CallStatus.OK)
    sdk = str(done["sdk_version"].mode().first()) if done.height else "unknown"
    version = (
        f"2 {config.alphagenome.model_version} {config.alphagenome.sequence_length} (SDK {sdk})"
    )
    evidence = validate_evidence(
        records.build_records(
            planned,
            records.summarise(
                cache.scan_scores().join(
                    calls.select(plan.CALL_KEYS).lazy(), on=plan.CALL_KEYS, how="semi"
                )
            ),
            calls,
            cache_calls,
            dataset_version=version,
        )
    )
    output = out_dir / "evidence_alphagenome.parquet"
    evidence.write_parquet(output)

    n_done = done.unique(plan.CALL_KEYS).height
    manifest = new_manifest("l3", config.run_id, config_path=config_path, inputs=inputs.values())
    manifest.sources = {"alphagenome": version}
    manifest.counts = {
        "calls_planned": calls.height,
        "calls_done": n_done,
        **{
            f"{m}:{s}:{r or '-'}": n
            for m, s, r, n in evidence.group_by("modality", "status", "absence_reason")
            .len()
            .sort("modality", "status")
            .rows()
        },
    }
    if n_done < calls.height:
        manifest.data_quality = DataQuality.DEGRADED
        manifest.warnings.append(
            f"{calls.height - n_done} of {calls.height} AlphaGenome calls not scored yet "
            "(absent: query_failed); re-run `regvar l3 score`"
        )
    write_manifest(manifest, out_dir, outputs=[output])
    return output
