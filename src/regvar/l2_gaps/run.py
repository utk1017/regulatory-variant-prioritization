"""Layer 2 entry point."""

from __future__ import annotations

from pathlib import Path

import polars as pl

from regvar.config import RunConfig
from regvar.l0_intake.panel import Scope, load_disease_tissue, load_panel
from regvar.l2_gaps.gaps import alphagenome_requests, availability, strata
from regvar.l2_gaps.relevance import annotate
from regvar.manifest import new_manifest, read_manifest, require_trustworthy, write_manifest
from regvar.ontology import Ontology
from regvar.paths import DataLayout
from regvar.schema import Label
from regvar.sources.raw import raw_file

OUT_OF_SCOPE = "out_of_scope"


def with_scope(strata_table: pl.DataFrame, panel: pl.DataFrame) -> pl.DataFrame:
    """Add ``in_scope``: False for genes whose mechanism no v1 evidence can observe."""
    scope = panel.group_by("gene_id").agg(in_scope=(pl.col("scope") == Scope.IN_SCOPE.value).any())
    table = strata_table.join(scope, on="gene_id", how="left")
    if table["in_scope"].null_count():
        raise ValueError("variants for genes missing from the panel")
    return table


def stratum_label_counts(strata_table: pl.DataFrame, variants: pl.DataFrame) -> pl.DataFrame:
    """The go/no-go table: labels per evidence stratum, and how many genes carry both labels.

    Genes outside the mechanism scope form their own group instead of joining a stratum.
    """
    labelled = strata_table.join(
        variants.filter(pl.col("is_labelled")).select("variant_key", "gene_id", "label"),
        on=["variant_key", "gene_id"],
    ).with_columns(
        stratum=pl.when(pl.col("in_scope")).then(pl.col("stratum")).otherwise(pl.lit(OUT_OF_SCOPE))
    )
    per_gene = labelled.group_by("stratum", "gene_id").agg(
        n_pathogenic=(pl.col("label") == Label.PATHOGENIC.value).sum(),
        n_benign=(pl.col("label") == Label.BENIGN.value).sum(),
    )
    return (
        per_gene.group_by("stratum")
        .agg(
            pl.col("n_pathogenic").sum(),
            pl.col("n_benign").sum(),
            n_genes=pl.len(),
            n_genes_with_both=((pl.col("n_pathogenic") > 0) & (pl.col("n_benign") > 0)).sum(),
        )
        .sort("stratum")
    )


def write_gaps(config: RunConfig, config_path: Path) -> tuple[Path, ...]:
    layout = DataLayout(config.data_dir)
    l1_dir = layout.run(config.run_id, "l1")
    require_trustworthy(read_manifest(l1_dir), allow_degraded=config.allow_degraded)
    inputs = {
        "evidence": l1_dir / "evidence.parquet",
        "variants": layout.run(config.run_id, "l0") / "variants.parquet",
        "panel": config.curated.panel,
        "disease_tissue": config.curated.disease_tissue,
        "context_map": config.curated.context_map,
        "uberon": raw_file(layout, "uberon", "uberon-basic.obo"),
        "cell_ontology": raw_file(layout, "cell_ontology", "cl-basic.obo"),
    }
    panel = load_panel(inputs["panel"])
    gene_contexts = panel.select("gene_id", "disease_id").join(
        load_disease_tissue(inputs["disease_tissue"], panel), on="disease_id"
    )
    ontology = Ontology.from_files(inputs["uberon"], inputs["cell_ontology"])
    variants = pl.read_parquet(inputs["variants"])
    annotated = annotate(
        pl.read_parquet(inputs["evidence"]),
        gene_contexts,
        pl.read_csv(inputs["context_map"], separator="\t", infer_schema_length=0),
        ontology,
    )
    available = availability(annotated)
    strata_table = with_scope(strata(available, variants), panel)
    requests = alphagenome_requests(available)
    counts = stratum_label_counts(strata_table, variants)

    out_dir = layout.run(config.run_id, "l2")
    out_dir.mkdir(parents=True, exist_ok=True)
    outputs = {
        "evidence_relevance": out_dir / "evidence_relevance.parquet",
        "availability": out_dir / "availability.parquet",
        "strata": out_dir / "strata.parquet",
        "alphagenome_queues": out_dir / "alphagenome_queues.parquet",
        "stratum_label_counts": out_dir / "stratum_label_counts.tsv",
    }
    annotated.write_parquet(outputs["evidence_relevance"])
    available.write_parquet(outputs["availability"])
    strata_table.write_parquet(outputs["strata"])
    requests.write_parquet(outputs["alphagenome_queues"])
    counts.write_csv(outputs["stratum_label_counts"], separator="\t")

    manifest = new_manifest("l2", config.run_id, config_path=config_path, inputs=inputs.values())
    manifest.counts = {
        **{f"stratum:{s}": n for s, n in strata_table.group_by("stratum").len().rows()},
        "out_of_scope_variants": int((~strata_table["in_scope"]).sum()),
        **{
            f"alphagenome:{m}:{p}": n
            for m, p, n in requests.group_by("alphagenome_modality", "purpose").len().rows()
        },
        "alphagenome_variants": requests["variant_key"].n_unique(),
    }
    write_manifest(manifest, out_dir, outputs=outputs.values())
    return tuple(outputs.values())
