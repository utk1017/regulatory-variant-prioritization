"""Layer 1 entry point: build and validate the EvidenceRecord table."""

from __future__ import annotations

from pathlib import Path

import polars as pl

from regvar.config import RunConfig, load_sources
from regvar.l0_intake.panel import load_panel
from regvar.l0_intake.run import MANE_GFF
from regvar.l1_evidence import adapters, training
from regvar.manifest import new_manifest, write_manifest
from regvar.paths import DataLayout
from regvar.rules import validate_evidence
from regvar.sources import crispr, griesemer, kircher, mane, splicevardb
from regvar.sources.fetch import read_fetch_record
from regvar.sources.raw import raw_file

# Modalities kept in the schema but out of scope for v1 (decided 2026-11-23): target genes of the
# panel's promoter / UTR / intronic variants are known, the one distal link (ZRS -> SHH) is curated,
# and GWAS, like QTLs, cannot test rare variants.
OUT_OF_SCOPE_V1 = ("e2g", "gwas")


def write_evidence(config: RunConfig, config_path: Path, sources_path: Path) -> Path:
    layout = DataLayout(config.data_dir)
    registry = load_sources(sources_path)
    version = {source.name: source.version for source in registry.sources}
    regional = {name: layout.regional(config.run_id, name) for name in ("gnomad", "phylop")}
    qtl_records = layout.regional(config.run_id, "eqtl_catalogue")
    qtl_datasets = qtl_records.with_name("eqtl_catalogue_datasets.parquet")
    inputs = {
        "variants": layout.run(config.run_id, "l0") / "variants.parquet",
        "panel": config.curated.panel,
        "context_map": config.curated.context_map,
        "kircher": raw_file(layout, "kircher_mpra", "elements.tsv.gz"),
        "griesemer_effects": raw_file(layout, "griesemer_mpra", "griesemer2021_table1_effects.csv"),
        "griesemer_oligos": raw_file(layout, "griesemer_mpra", "griesemer2021_table2_oligos.csv"),
        "chain": raw_file(layout, "liftover_hg19_hg38", "hg19ToHg38.over.chain.gz"),
        "mane": raw_file(layout, "mane", MANE_GFF),
        "splicevardb": raw_file(layout, "splicevardb", "SVDB.bb"),
        "qtl_records": qtl_records,
        "qtl_datasets": qtl_datasets,
        **regional,
    }
    variants = pl.read_parquet(inputs["variants"])
    panel = load_panel(inputs["panel"])
    context_map = pl.read_csv(inputs["context_map"], separator="\t", infer_schema_length=0)
    gnomad = pl.read_parquet(inputs["gnomad"])
    evidence = config.evidence
    warnings = [f"{m}: out of scope for v1 (schema slot kept)" for m in OUT_OF_SCOPE_V1]
    transcripts, features = mane.parse_gff(inputs["mane"])
    utr_effects = griesemer.parse(
        inputs["griesemer_effects"], inputs["griesemer_oligos"], inputs["chain"]
    )

    parts = [
        adapters.population(variants, gnomad, version["gnomad"]),
        adapters.kircher_mpra(
            variants,
            kircher.parse(inputs["kircher"]),
            panel,
            context_map,
            fdr=evidence.mpra_fdr,
            version=version["kircher_mpra"],
        ),
        adapters.conservation(variants, pl.read_parquet(inputs["phylop"]), version["phylop"]),
        adapters.utr_mpra(
            variants,
            utr_effects,
            context_map,
            fdr=evidence.mpra_fdr,
            version=version["griesemer_mpra"],
        ),
        adapters.qtl(
            variants,
            gnomad,
            pl.read_parquet(qtl_records),
            pl.read_parquet(qtl_datasets),
            min_af=evidence.qtl_min_af,
            pvalue=evidence.qtl_pvalue,
            version=version["eqtl_catalogue"],
        ),
    ]
    crispr_files = [
        Path(item.path) for item in read_fetch_record(layout, "crispr_benchmark").files.values()
    ]
    inputs |= {f"crispr_{i}": path for i, path in enumerate(crispr_files)}
    parts.append(
        adapters.crispr(
            variants, crispr.parse(crispr_files), context_map, version=version["crispr_benchmark"]
        )
    )
    parts.append(
        adapters.splicing_assay(
            variants,
            splicevardb.parse(inputs["splicevardb"]),
            transcripts,
            version=version["splicevardb"],
        )
    )

    table = validate_evidence(pl.concat(parts))
    out_dir = layout.run(config.run_id, "l1")
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / "evidence.parquet"
    table.write_parquet(out)

    # Stage-1 training set: Griesemer 3'UTR variants outside the panel (never scored)
    training_variants, training_records = training.training_set(
        utr_effects,
        transcripts,
        features,
        variants,
        context_map,
        fdr=evidence.mpra_fdr,
        version=version["griesemer_mpra"],
    )
    training_out = (out_dir / "training_variants.parquet", out_dir / "training_evidence.parquet")
    training_variants.write_parquet(training_out[0])
    validate_evidence(training_records).write_parquet(training_out[1])

    manifest = new_manifest("l1", config.run_id, config_path=config_path, inputs=inputs.values())
    manifest.sources = {
        name: version[name]
        for name in (
            "gnomad",
            "kircher_mpra",
            "phylop",
            "griesemer_mpra",
            "eqtl_catalogue",
            "splicevardb",
        )
    }
    status_counts = table.group_by("modality", "status").len()
    manifest.counts = {
        f"{modality}:{status}": count
        for modality, status, count in status_counts.sort("modality", "status").rows()
    }
    manifest.counts |= {
        "training_variants": training_variants.height,
        "training_records": training_records.height,
    }
    manifest.warnings = warnings
    write_manifest(manifest, out_dir, outputs=[out, *training_out])
    return out
