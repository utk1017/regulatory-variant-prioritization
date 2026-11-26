"""Layer 0 entry points: read fetched sources, write step outputs with manifests."""

from __future__ import annotations

from pathlib import Path

import polars as pl

from regvar.config import RunConfig
from regvar.genome import ref_mismatches
from regvar.l0_intake.circularity import circularity_flags
from regvar.l0_intake.gene_context import build_gene_context
from regvar.l0_intake.panel import candidate_genes, load_panel
from regvar.l0_intake.variant_sets import (
    assemble,
    clinvar_variants,
    in_scope,
    label_counts,
    locate,
    panel_regions,
    population_sample,
    saturation_variants,
)
from regvar.manifest import DataQuality, new_manifest, write_manifest
from regvar.paths import DataLayout
from regvar.regional import panel_regions_path
from regvar.sources import clingen, clinvar, dosage, g2p, kircher, mane, screen
from regvar.sources.fetch import read_fetch_record
from regvar.sources.raw import raw_file
from regvar.sources.reference import RegionSequences

MANE_GFF = "MANE.GRCh38.v1.5.ensembl_genomic.gff.gz"


def _clinvar_vcf(layout: DataLayout) -> Path:
    files = read_fetch_record(layout, "clinvar").files
    (name,) = (name for name in files if name.endswith(".vcf.gz"))
    return raw_file(layout, "clinvar", name)


def _only_file(layout: DataLayout, source: str) -> Path:
    (name,) = read_fetch_record(layout, source).files
    return raw_file(layout, source, name)


def _clinvar_records(config: RunConfig, path: Path) -> pl.DataFrame:
    records = clinvar.parse(
        path,
        include_likely=config.variant_sets.include_likely,
        classified_only=True,
        min_review_stars=config.variant_sets.min_review_stars,
        noncoding_only=True,
    )
    return records.filter(~pl.col("somatic_only"))


def write_candidates(config: RunConfig, config_path: Path) -> Path:
    """Data-driven candidate genes for panel curation -> l0/panel_candidates.tsv."""
    layout = DataLayout(config.data_dir)
    inputs = {
        "clinvar": _clinvar_vcf(layout),
        "mane": raw_file(layout, "mane", MANE_GFF),
        "clingen_validity": _only_file(layout, "clingen_validity"),
        "g2p": _only_file(layout, "g2p"),
        "kircher_mpra": _only_file(layout, "kircher_mpra"),
    }
    transcripts, features = mane.parse_gff(inputs["mane"])
    candidates = candidate_genes(
        clinvar=_clinvar_records(config, inputs["clinvar"]),
        transcripts=transcripts,
        features=features,
        validity=clingen.parse_validity(inputs["clingen_validity"]),
        g2p=g2p.parse(inputs["g2p"]),
        kircher_regions=kircher.element_regions(kircher.parse(inputs["kircher_mpra"])),
        config=config.regions,
        min_review_stars=config.variant_sets.min_review_stars,
    )
    out_dir = layout.run(config.run_id, "l0")
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / "panel_candidates.tsv"
    candidates.write_csv(out, separator="\t")
    manifest = new_manifest(
        "l0_candidates", config.run_id, config_path=config_path, inputs=inputs.values()
    )
    manifest.counts = {"genes": candidates.height}
    write_manifest(manifest, out_dir / "candidates", outputs=[out])
    return out


def write_panel(config: RunConfig, config_path: Path) -> tuple[Path, Path]:
    """Panel regions and gene context -> l0/panel_regions.parquet, l0/gene_context.parquet."""
    layout = DataLayout(config.data_dir)
    inputs = {
        "panel": config.curated.panel,
        "mane": raw_file(layout, "mane", MANE_GFF),
        "collins_dosage": _only_file(layout, "collins_dosage"),
        "clingen_dosage": _only_file(layout, "clingen_dosage"),
        "gnomad_constraint": _only_file(layout, "gnomad_constraint"),
    }
    panel = load_panel(inputs["panel"])
    transcripts, _ = mane.parse_gff(inputs["mane"])
    regions = panel_regions(panel, transcripts, config.regions.promoter_bp)
    context = build_gene_context(
        panel,
        dosage.parse_collins(inputs["collins_dosage"]),
        clingen.parse_dosage(inputs["clingen_dosage"]),
        dosage.parse_gnomad_constraint(inputs["gnomad_constraint"]),
    )
    out_dir = layout.run(config.run_id, "l0")
    out_dir.mkdir(parents=True, exist_ok=True)
    regions_out, context_out = (
        panel_regions_path(layout, config.run_id),
        out_dir / "gene_context.parquet",
    )
    regions.write_parquet(regions_out)
    context.write_parquet(context_out)
    manifest = new_manifest(
        "l0_panel", config.run_id, config_path=config_path, inputs=inputs.values()
    )
    manifest.counts = {
        "gene_disease_pairs": panel.height,
        "regions": regions.height,
        "region_bp": int((regions["end"] - regions["start"] + 1).sum()),
    }
    write_manifest(manifest, out_dir / "panel", outputs=[regions_out, context_out])
    return regions_out, context_out


def write_variants(config: RunConfig, config_path: Path) -> Path:
    """All variant sets with region classes, cCREs and circularity flags -> l0/variants.parquet."""
    layout = DataLayout(config.data_dir)
    regions_path = panel_regions_path(layout, config.run_id)
    inputs = {
        "panel": config.curated.panel,
        "panel_regions": regions_path,
        "clinvar": _clinvar_vcf(layout),
        "clinvar_citations": _only_file(layout, "clinvar_citations"),
        "clinvar_submissions": _only_file(layout, "clinvar_submissions"),
        "mane": raw_file(layout, "mane", MANE_GFF),
        "screen": _only_file(layout, "screen"),
        "kircher_mpra": _only_file(layout, "kircher_mpra"),
        "gnomad": layout.regional(config.run_id, "gnomad"),
        "reference": layout.regional(config.run_id, "reference"),
    }
    panel = load_panel(inputs["panel"])
    regions = pl.read_parquet(regions_path)
    transcripts, features = mane.parse_gff(inputs["mane"])

    def scoped(frame: pl.DataFrame) -> pl.DataFrame:
        return in_scope(frame, transcripts, features, config.regions)

    labelled = scoped(clinvar_variants(_clinvar_records(config, inputs["clinvar"]), regions))
    saturation = scoped(saturation_variants(kircher.parse(inputs["kircher_mpra"]), panel))
    gnomad = scoped(
        locate(pl.read_parquet(inputs["gnomad"]), regions).select(
            "variant_key", "chrom", "pos", "ref", "alt", "gene_id"
        )
    )
    population = population_sample(
        gnomad, regions, labelled, config.variant_sets.population_per_gene, config.seed
    )
    variants = assemble(labelled, saturation, population)

    warnings: list[str] = []
    bad_ref = ref_mismatches(variants, RegionSequences(pl.read_parquet(inputs["reference"])))
    if bad_ref.height:
        warnings.append(f"{bad_ref.height} variants dropped: ref allele differs from GRCh38")
        variants = variants.join(bad_ref, on=["chrom", "pos", "ref"], how="anti")

    ccres = screen.overlaps(variants, screen.parse(inputs["screen"]))
    ids = variants["clinvar_id"].drop_nulls().unique().to_list()
    flags = circularity_flags(
        pl.Series(ids, dtype=pl.Utf8),
        clinvar.parse_citations(inputs["clinvar_citations"], ids),
        clinvar.parse_submissions(inputs["clinvar_submissions"], ids),
        config.circularity,
    )
    variants = variants.join(ccres, on=["chrom", "pos"], how="left").join(
        flags, on="clinvar_id", how="left"
    )

    out_dir = layout.run(config.run_id, "l0")
    out = out_dir / "variants.parquet"
    counts_out = out_dir / "label_counts.tsv"
    variants.write_parquet(out)
    label_counts(variants).write_csv(counts_out, separator="\t")
    manifest = new_manifest(
        "l0_variants", config.run_id, config_path=config_path, inputs=inputs.values()
    )
    manifest.counts = {
        "variant_gene_rows": variants.height,
        "labelled": int(variants["is_labelled"].sum()),
        "vus": int(variants["is_vus"].sum()),
        "saturation": int(variants["is_saturation"].sum()),
        "population": int(variants["is_population"].sum()),
    }
    manifest.warnings = warnings
    manifest.data_quality = DataQuality.OK
    write_manifest(manifest, out_dir / "variants", outputs=[out, counts_out])
    return out
