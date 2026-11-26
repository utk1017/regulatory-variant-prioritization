"""Layer 0 variant sets: labelled, VUS, saturation (Kircher MPRA) and gnomAD population sample.

Every variant is assigned to a panel gene, classified relative to that gene's MANE Select
transcript, and kept only if its region class is in scope and it is not coding or splice-adjacent
in any gene. One row per (variant, gene); a variant can belong to several sets.
"""

from __future__ import annotations

import duckdb
import polars as pl

from regvar.config import RegionsConfig
from regvar.l0_intake.panel import extra_regions
from regvar.l0_intake.regions import classify, gene_windows, protein_or_splice_positions
from regvar.schema import REGULATORY_CLASSES, Label

VUS = "vus"
_SNV = ["variant_key", "chrom", "pos", "ref", "alt"]


def panel_regions(panel: pl.DataFrame, transcripts: pl.DataFrame, promoter_bp: int) -> pl.DataFrame:
    """Regions searched for each panel gene: its core window plus curated distal elements.

    Columns: gene_id, gene_symbol, chrom, start, end, kind ("window" | "extra").
    """
    symbols = panel.select("gene_id", "gene_symbol").unique()
    windows = (
        gene_windows(transcripts, promoter_bp)
        .join(symbols.select("gene_id"), on="gene_id")
        .with_columns(kind=pl.lit("window"))
    )
    extras = extra_regions(panel).join(symbols, on="gene_id").with_columns(kind=pl.lit("extra"))
    columns = ["gene_id", "gene_symbol", "chrom", "start", "end", "kind"]
    missing = set(symbols["gene_id"]) - set(windows["gene_id"])
    if missing:
        raise ValueError(f"Panel genes without a MANE Select transcript: {sorted(missing)}")
    return pl.concat([windows.select(columns), extras.select(columns)]).sort("chrom", "start")


def locate(variants: pl.DataFrame, regions: pl.DataFrame) -> pl.DataFrame:
    """Join variants to every panel region containing them (adds gene_id, gene_symbol, kind)."""
    with duckdb.connect() as connection:
        connection.register("v", variants.to_arrow())
        connection.register("r", regions.to_arrow())
        located: pl.DataFrame = connection.sql(
            "SELECT v.*, r.gene_id, r.gene_symbol, r.kind FROM v JOIN r "
            'ON v.chrom = r.chrom AND v.pos BETWEEN r.start AND r."end"'
        ).pl()
    return located


def clinvar_variants(clinvar: pl.DataFrame, regions: pl.DataFrame) -> pl.DataFrame:
    """ClinVar P/LP, B/LB and VUS records assigned to panel genes.

    Inside a gene's own window the record must name the gene (ClinVar's clinical assignment);
    inside a curated distal element (e.g. ZRS for SHH) any record is taken.
    """
    located = locate(clinvar.filter(pl.col("label").is_not_null()), regions)
    assigned = located.filter(
        (pl.col("kind") == "extra") | pl.col("gene_symbols").list.contains(pl.col("gene_symbol"))
    )
    return assigned.select(
        *_SNV, "gene_id", "label", "clinvar_id", "review_stars", "clnsig"
    ).unique(["variant_key", "gene_id"])


def saturation_variants(kircher: pl.DataFrame, panel: pl.DataFrame) -> pl.DataFrame:
    """Kircher SNVs in the elements of panel genes. Columns: SNV fields, gene_id, element."""
    elements = panel.filter(pl.col("kircher_element") != "").select(
        "gene_id", element=pl.col("kircher_element")
    )
    return (
        kircher.join(elements, on="element")
        .select(*_SNV, "gene_id", "element")
        .unique(["variant_key", "gene_id"])
    )


def in_scope(
    variants: pl.DataFrame,
    transcripts: pl.DataFrame,
    features: pl.DataFrame,
    config: RegionsConfig,
) -> pl.DataFrame:
    """Classify by region and keep in-scope, non-coding, non-splice-adjacent positions."""
    classified = classify(variants, transcripts, features, config).filter(
        pl.col("region_class").is_in(sorted(c.value for c in REGULATORY_CLASSES))
    )
    masked = protein_or_splice_positions(classified, transcripts, features, config.splice_window_bp)
    return classified.join(masked, on=["chrom", "pos"], how="anti")


def population_sample(
    gnomad: pl.DataFrame, regions: pl.DataFrame, exclude: pl.DataFrame, per_gene: int, seed: int
) -> pl.DataFrame:
    """A uniform random sample of gnomAD genome SNVs per gene, excluding ClinVar-classified ones.

    The sample is treated as an unlabelled mixture of pathogenic and benign variants in Layer 6,
    never as benign. ``gnomad`` must already be classified and in scope. Candidates are sorted
    before the seeded shuffle, so the sample does not depend on input row order.
    """
    candidates = gnomad.join(
        exclude.select("variant_key", "gene_id"), on=["variant_key", "gene_id"], how="anti"
    ).sort("gene_id", "chrom", "pos", "ref", "alt")
    return (
        candidates.with_columns(rank=pl.int_range(pl.len()).shuffle(seed=seed).over("gene_id"))
        .filter(pl.col("rank") < per_gene)
        .drop("rank")
        .join(regions.select("gene_id").unique(), on="gene_id")
    )


def assemble(
    clinvar: pl.DataFrame, saturation: pl.DataFrame, population: pl.DataFrame
) -> pl.DataFrame:
    """One row per (variant, gene) with set-membership flags.

    Inputs must already be classified (region_class, tss_distance). Columns: SNV fields, gene_id,
    region_class, tss_distance, label, clinvar_id, review_stars, clnsig, element,
    is_labelled, is_vus, is_saturation, is_population.
    """
    keys = ["variant_key", "gene_id"]
    base = pl.concat(
        [
            frame.select(*_SNV, "gene_id", "region_class", "tss_distance")
            for frame in (clinvar, saturation, population)
        ]
    ).unique(keys)
    return (
        base.join(
            clinvar.select(*keys, "label", "clinvar_id", "review_stars", "clnsig"),
            on=keys,
            how="left",
        )
        .join(saturation.select(*keys, "element"), on=keys, how="left")
        .join(
            population.select(*keys).with_columns(is_population=pl.lit(True)), on=keys, how="left"
        )
        .with_columns(
            is_labelled=pl.col("label").is_in([Label.PATHOGENIC.value, Label.BENIGN.value]),
            is_vus=pl.col("label") == VUS,
            is_saturation=pl.col("element").is_not_null(),
            is_population=pl.col("is_population").fill_null(False),
        )
        .with_columns(pl.col("is_labelled", "is_vus").fill_null(False))
        .sort("gene_id", "chrom", "pos", "variant_key")
    )


def label_counts(variants: pl.DataFrame) -> pl.DataFrame:
    """Labelled counts per gene x region class x MPRA coverage (the phase-1 go/no-go table)."""
    return (
        variants.filter(pl.col("is_labelled"))
        .with_columns(mpra=pl.col("is_saturation"))
        .group_by("gene_id", "region_class", "mpra")
        .agg(
            n_pathogenic=(pl.col("label") == Label.PATHOGENIC.value).sum(),
            n_benign=(pl.col("label") == Label.BENIGN.value).sum(),
        )
        .sort("gene_id", "region_class", "mpra")
    )
