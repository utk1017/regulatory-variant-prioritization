"""Layer 4 entry point: measurement table, channel scales and the variant table."""

from __future__ import annotations

from pathlib import Path

import polars as pl

from regvar.config import RunConfig
from regvar.l0_intake.panel import load_disease_tissue, load_panel
from regvar.l2_gaps.relevance import annotate
from regvar.l4_measurement import features, gap_rule, measurements
from regvar.manifest import new_manifest, read_manifest, require_trustworthy, write_manifest
from regvar.ontology import Ontology
from regvar.paths import DataLayout
from regvar.sources.raw import raw_file


def write_measurements(config: RunConfig, config_path: Path) -> tuple[Path, ...]:
    layout = DataLayout(config.data_dir)
    run = {step: layout.run(config.run_for(step), step) for step in ("l0", "l1", "l2", "l3")}
    for step in ("l2", "l3"):
        require_trustworthy(read_manifest(run[step]), allow_degraded=config.allow_degraded)
    inputs = {
        "evidence": run["l2"] / "evidence_relevance.parquet",
        "alphagenome": run["l3"] / "evidence_alphagenome.parquet",
        "queues": run["l2"] / "alphagenome_queues.parquet",
        "availability": run["l2"] / "availability.parquet",
        "strata": run["l2"] / "strata.parquet",
        "variants": run["l0"] / "variants.parquet",
        "gene_context": run["l0"] / "gene_context.parquet",
        "training_variants": run["l1"] / "training_variants.parquet",
        "training_evidence": run["l1"] / "training_evidence.parquet",
        "panel": config.curated.panel,
        "disease_tissue": config.curated.disease_tissue,
        "context_map": config.curated.context_map,
        **(
            {"unobservable_assays": config.curated.unobservable_assays}
            if config.curated.unobservable_assays
            else {}
        ),
        "uberon": raw_file(layout, "uberon", "uberon-basic.obo"),
        "cell_ontology": raw_file(layout, "cell_ontology", "cl-basic.obo"),
    }
    panel = load_panel(inputs["panel"])
    gene_contexts = panel.select("gene_id", "disease_id").join(
        load_disease_tissue(inputs["disease_tissue"], panel), on="disease_id"
    )
    context_map = pl.read_csv(inputs["context_map"], separator="\t", infer_schema_length=0)
    ontology = Ontology.from_files(inputs["uberon"], inputs["cell_ontology"])
    variants = pl.read_parquet(inputs["variants"])
    training_variants = pl.read_parquet(inputs["training_variants"])
    evidence = pl.read_parquet(inputs["evidence"])
    training_lab = pl.read_parquet(inputs["training_evidence"]).with_columns(
        relevance=pl.lit("primary"), relevant=pl.lit(True)
    )
    alphagenome = annotate(
        pl.read_parquet(inputs["alphagenome"]), gene_contexts, context_map, ontology
    )
    located = pl.concat(
        [
            variants.select("variant_key", "gene_id", "region_class", "tss_distance"),
            training_variants.select("variant_key", "gene_id", "region_class", "tss_distance"),
        ]
    )
    lab = measurements.lab_measurements(
        pl.concat([evidence, training_lab.select(evidence.columns)]), config.measurement
    )
    queues = pl.read_parquet(inputs["queues"])
    extra_gaps = None
    if "unobservable_assays" in inputs:
        unobservable = gap_rule.load_unobservable(inputs["unobservable_assays"], panel)
        lab = gap_rule.mark_unobservable(lab, unobservable)
        extra_gaps = gap_rule.unobservable_gaps(
            pl.read_parquet(inputs["availability"]), queues, unobservable
        )
    table, scales = measurements.build(
        lab,
        measurements.alphagenome_measurements(
            alphagenome, queues, located, config.measurement.gap_rule, extra_gaps
        ),
        training_variants,
        config.measurement.min_scale,
    )
    variant_table = features.variant_table(
        variants,
        pl.read_parquet(inputs["strata"]),
        pl.read_parquet(inputs["gene_context"]),
        evidence,
    )

    out_dir = layout.run(config.run_id, "l4")
    out_dir.mkdir(parents=True, exist_ok=True)
    outputs = {
        "measurements": out_dir / "measurements.parquet",
        "scales": out_dir / "channel_scales.parquet",
        "variants": out_dir / "variants.parquet",
    }
    table.write_parquet(outputs["measurements"])
    scales.write_parquet(outputs["scales"])
    variant_table.write_parquet(outputs["variants"])

    manifest = new_manifest("l4", config.run_id, config_path=config_path, inputs=inputs.values())
    manifest.counts = {
        "records": table.height,
        "scored_records": int(table["scoring_use"].sum()),
        "training_records": int(table["training_only"].sum()),
        "unobservable_gap_outputs": 0 if extra_gaps is None else extra_gaps.height,
        "variants": variant_table.height,
        **{f"group:{group}": n for group, n in table.group_by("group").len().sort("group").rows()},
    }
    skipped = evidence.filter(
        pl.col("modality").is_in(["crispr"]) & pl.col("status").is_in(measurements.PRESENT)
    ).height
    if skipped:
        manifest.warnings.append(
            f"{skipped} element-level CRISPR results not used by stage 1 (no link factor in v1)"
        )
    write_manifest(manifest, out_dir, outputs=outputs.values())
    return tuple(outputs.values())
