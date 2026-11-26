"""The analysis panel: curated gene-disease pairs, and a data-driven candidate list for curation."""

from __future__ import annotations

from enum import StrEnum
from pathlib import Path

import polars as pl

from regvar.config import RegionsConfig
from regvar.l0_intake.regions import classify, gene_windows, protein_or_splice_positions
from regvar.schema import REGULATORY_CLASSES, Label
from regvar.sources.clingen import VALIDITY_ORDER


class Mechanism(StrEnum):
    LOSS_OF_FUNCTION = "loss_of_function"
    GAIN_OF_FUNCTION = "gain_of_function"
    UNKNOWN = "unknown"


class Inheritance(StrEnum):
    """ClinGen mode-of-inheritance codes."""

    AD = "AD"  # autosomal dominant
    AR = "AR"  # autosomal recessive
    SD = "SD"  # semidominant
    XL = "XL"  # X-linked


class Selection(StrEnum):
    KIRCHER = "kircher"
    CLINVAR_NONCODING = "clinvar_noncoding"


class Scope(StrEnum):
    """Whether the gene's regulatory mechanism is one the v1 evidence can observe."""

    IN_SCOPE = "in_scope"
    # Acts on translation (iron-responsive element, upstream ORF). No v1 lab modality and no
    # AlphaGenome output measures it, so the gene is kept out of fitting and calibration and is
    # reported separately in the evaluation (decided 2026-11-23).
    TRANSLATION = "translation"


PANEL_COLUMNS = (
    "gene_symbol",
    "gene_id",
    "disease_id",
    "disease_label",
    "mechanism",
    "inheritance",
    "kircher_element",
    "extra_regions",
    "selection",
    "scope",
    "notes",
)


def load_panel(path: Path) -> pl.DataFrame:
    """Read and validate the curated panel."""
    panel = pl.read_csv(path, separator="\t", infer_schema_length=0).with_columns(
        pl.all().fill_null("")
    )
    if tuple(panel.columns) != PANEL_COLUMNS:
        raise ValueError(f"{path}: columns must be {PANEL_COLUMNS}, got {tuple(panel.columns)}")
    for column, allowed in (
        ("mechanism", Mechanism),
        ("inheritance", Inheritance),
        ("selection", Selection),
        ("scope", Scope),
    ):
        bad = panel.filter(~pl.col(column).is_in([value.value for value in allowed]))
        if bad.height:
            raise ValueError(f"{path}: invalid {column} for {bad['gene_symbol'].to_list()}")
    duplicated = panel.filter(pl.struct("gene_id", "disease_id").is_duplicated())
    if duplicated.height:
        pairs = duplicated["gene_symbol"].to_list()
        raise ValueError(f"{path}: duplicate gene-disease pairs {pairs}")
    return panel


def extra_regions(panel: pl.DataFrame) -> pl.DataFrame:
    """Curated distal elements per gene: gene_id, chrom, start, end."""
    return (
        panel.select("gene_id", region=pl.col("extra_regions").str.split(";"))
        .explode("region")
        .filter(pl.col("region").str.len_chars() > 0)
        .with_columns(parts=pl.col("region").str.extract_groups(r"^(?:chr)?(\w+):(\d+)-(\d+)$"))
        .select(
            "gene_id",
            chrom=pl.col("parts").struct.field("1"),
            start=pl.col("parts").struct.field("2").cast(pl.Int64),
            end=pl.col("parts").struct.field("3").cast(pl.Int64),
        )
        .unique()
    )


def candidate_genes(
    clinvar: pl.DataFrame,
    transcripts: pl.DataFrame,
    features: pl.DataFrame,
    validity: pl.DataFrame,
    g2p: pl.DataFrame,
    kircher_regions: pl.DataFrame,
    config: RegionsConfig,
    min_review_stars: int = 1,
) -> pl.DataFrame:
    """Per-gene counts of classified ClinVar SNVs in regulatory regions, with curation context.

    A ClinVar SNV is counted for gene G when ClinVar lists G and the SNV lies in G's window
    (promoter through transcript end). Distal enhancers (e.g. ZRS) are invisible here by design;
    they enter the panel through curated ``extra_regions``.
    """
    classified = (
        clinvar.filter(
            pl.col("label").is_not_null()
            & (pl.col("review_stars") >= min_review_stars)
            & ~pl.col("somatic_only")
        )
        .explode("gene_symbols")
        .rename({"gene_symbols": "gene_symbol"})
        .join(gene_windows(transcripts, config.promoter_bp), on=["gene_symbol", "chrom"])
        .filter(pl.col("pos").is_between(pl.col("start"), pl.col("end")))
        .select("gene_id", "gene_symbol", "chrom", "pos", "variant_key", "label")
    )
    regulatory = classify(classified, transcripts, features, config).filter(
        pl.col("region_class").is_in(sorted(c.value for c in REGULATORY_CLASSES))
    )
    masked = protein_or_splice_positions(regulatory, transcripts, features, config.splice_window_bp)
    regulatory = regulatory.join(masked, on=["chrom", "pos"], how="anti")
    is_pathogenic = pl.col("label") == Label.PATHOGENIC.value
    counts = regulatory.group_by("gene_id", "gene_symbol").agg(
        n_pathogenic=(pl.col("label") == Label.PATHOGENIC.value).sum(),
        n_benign=(pl.col("label") == Label.BENIGN.value).sum(),
        n_vus=(pl.col("label") == "vus").sum(),
        **{
            f"p_{region.value}": (is_pathogenic & (pl.col("region_class") == region.value)).sum()
            for region in sorted(REGULATORY_CLASSES)
        },
    )
    rank = {name: i for i, name in enumerate(VALIDITY_ORDER)}
    best_validity = (
        validity.with_columns(rank=pl.col("classification").replace_strict(rank, default=99))
        .sort("rank")
        .group_by("gene_symbol")
        .agg(
            clingen_best=pl.col("classification").first(),
            clingen_moi=pl.col("moi").unique().sort().str.join(","),
        )
    )
    mechanisms = g2p.group_by("gene_symbol").agg(
        g2p_mechanism=pl.col("molecular_mechanism").unique().sort().str.join(","),
        g2p_inheritance=pl.col("allelic_requirement").unique().sort().str.join(","),
    )
    windows = gene_windows(transcripts, config.promoter_bp)
    kircher = (
        windows.join(kircher_regions, on="chrom", suffix="_element")
        .filter(
            (pl.col("start_element") <= pl.col("end")) & (pl.col("end_element") >= pl.col("start"))
        )
        .group_by("gene_id")
        .agg(kircher_element=pl.col("element").sort().str.join(","))
    )
    return (
        counts.join(best_validity, on="gene_symbol", how="left")
        .join(mechanisms, on="gene_symbol", how="left")
        .join(kircher, on="gene_id", how="left")
        .sort(
            pl.col("kircher_element").is_null(),
            "n_pathogenic",
            "n_benign",
            descending=[False, True, True],
        )
    )


class Relevance(StrEnum):
    PRIMARY = "primary"  # the disease-causing cell type or tissue
    SECONDARY = "secondary"  # involved, but not the main site


DISEASE_TISSUE_COLUMNS = ("disease_id", "context_curie", "context_label", "relevance", "rationale")


def load_disease_tissue(path: Path, panel: pl.DataFrame) -> pl.DataFrame:
    """Read and validate the curated disease -> tissue / cell-type table against the panel."""
    table = pl.read_csv(path, separator="\t", infer_schema_length=0)
    if tuple(table.columns) != DISEASE_TISSUE_COLUMNS:
        raise ValueError(f"{path}: columns must be {DISEASE_TISSUE_COLUMNS}")
    bad_curie = table.filter(~pl.col("context_curie").str.contains(r"^(UBERON|CL):\d{7}$"))
    if bad_curie.height:
        raise ValueError(f"{path}: not UBERON/CL CURIEs: {bad_curie['context_curie'].to_list()}")
    bad_relevance = table.filter(~pl.col("relevance").is_in([r.value for r in Relevance]))
    if bad_relevance.height:
        raise ValueError(f"{path}: invalid relevance {bad_relevance['relevance'].to_list()}")
    uncovered = set(panel["disease_id"]) - set(
        table.filter(pl.col("relevance") == Relevance.PRIMARY.value)["disease_id"]
    )
    if uncovered:
        raise ValueError(f"{path}: panel diseases without a primary context: {sorted(uncovered)}")
    return table
