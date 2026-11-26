"""eQTL Catalogue (release 8): expression and splicing QTL full summary statistics.

Full summary statistics list every tested variant, so a variant present with a large p-value is a
genuine tested-null. Only datasets from tissues related to the gene's disease are queried, and
only around the panel's common variants (rare variants cannot be tested by QTL studies).
"""

from __future__ import annotations

from pathlib import Path

import httpx
import polars as pl

from regvar.ontology import Ontology
from regvar.sources.gnomad import merge_regions

QUANT_METHODS = {"ge": "eqtl", "leafcutter": "sqtl"}  # quant method -> modality
SUMSTAT_COLUMNS = (
    "molecular_trait_id", "chromosome", "position", "ref", "alt", "variant", "ma_samples", "maf",
    "pvalue", "beta", "se", "type", "ac", "an", "r2", "molecular_trait_object_id", "gene_id",
    "median_tpm", "rsid",
)  # fmt: skip


def parse_metadata(path: Path) -> pl.DataFrame:
    """Naive-condition expression and splicing datasets.

    Columns: dataset_id, study_id, study_label, tissue_curie, tissue_label, sample_size,
    quant_method.
    """
    raw = pl.read_csv(path, separator="\t", infer_schema_length=0)
    return raw.filter(
        (pl.col("condition_label") == "naive") & pl.col("quant_method").is_in(list(QUANT_METHODS))
    ).select(
        "dataset_id", "study_id", "study_label",
        tissue_curie=pl.col("tissue_id").str.replace("_", ":"),
        tissue_label="tissue_label",
        sample_size=pl.col("sample_size").cast(pl.Int64),
        quant_method="quant_method",
    )  # fmt: skip


def select_datasets(
    metadata: pl.DataFrame,
    gene_contexts: pl.DataFrame,
    ontology: Ontology,
    per_gene: int | None,
) -> pl.DataFrame:
    """Datasets whose tissue is related to one of the gene's disease contexts.

    ``gene_contexts`` has gene_id, context_curie, relevance. Datasets are ordered primary-relevance
    tissues first, then larger studies; ``per_gene`` keeps the best N per gene and quant method
    (None keeps all, e.g. before checking which publish full statistics).
    """
    rank = {"primary": 0, "secondary": 1}
    pairs = []
    for gene_id, context, relevance in gene_contexts.select(
        "gene_id", "context_curie", "relevance"
    ).iter_rows():
        for dataset_id, tissue in metadata.select("dataset_id", "tissue_curie").iter_rows():
            if ontology.related(tissue, context):
                pairs.append((gene_id, dataset_id, rank[relevance]))
    matched = (
        pl.DataFrame(
            pairs,
            schema={"gene_id": pl.Utf8, "dataset_id": pl.Utf8, "relevance_rank": pl.Int64},
            orient="row",
        )
        .group_by("gene_id", "dataset_id")
        .agg(pl.col("relevance_rank").min())
        .join(metadata, on="dataset_id")
    )
    ordered = matched.sort("relevance_rank", "sample_size", descending=[False, True])
    return top_per_gene(ordered, per_gene) if per_gene is not None else ordered


def top_per_gene(selection: pl.DataFrame, per_gene: int) -> pl.DataFrame:
    """Best ``per_gene`` datasets per gene and quant method (input already in preference order)."""
    return (
        selection.group_by("gene_id", "quant_method", maintain_order=True)
        .head(per_gene)
        .sort("gene_id", "quant_method", "relevance_rank")
    )


def _float(value: str) -> float | None:
    return None if value in ("NA", "") else float(value)


def _parse(row: tuple[str, ...]) -> dict[str, object]:
    record = dict(zip(SUMSTAT_COLUMNS, row, strict=True))
    to_float = _float
    return {
        "chrom": record["chromosome"],
        "pos": int(record["position"]),
        "ref": record["ref"],
        "alt": record["alt"],
        "gene_id": record["gene_id"],
        "molecular_trait_id": record["molecular_trait_id"],
        "beta": to_float(record["beta"]),
        "se": to_float(record["se"]),
        "pvalue": to_float(record["pvalue"]),
        "maf": to_float(record["maf"]),
        "an": int(record["an"]) if record["an"] not in ("NA", "") else None,
    }


def fetch(
    common: pl.DataFrame, selection: pl.DataFrame, url_template: str, cluster_bp: int = 5000
) -> pl.DataFrame:
    """Summary statistics of the selected datasets at the common variants' positions.

    ``common`` has variant_key, gene_id, chrom, pos, ref, alt. Returns one row per variant, gene
    and dataset; for splicing, the intron with the smallest p-value is kept.
    """
    import pysam

    rows: list[dict[str, object]] = []
    for (dataset_id, study_id), datasets in selection.group_by(
        "dataset_id", "study_id", maintain_order=True
    ):
        genes = set(datasets["gene_id"])
        targets = common.filter(pl.col("gene_id").is_in(list(genes)))
        if targets.is_empty():
            continue
        wanted = {
            (row["gene_id"], row["pos"], row["ref"], row["alt"]): row["variant_key"]
            for row in targets.iter_rows(named=True)
        }
        regions = targets.select("chrom", start=pl.col("pos"), end=pl.col("pos")).with_columns(
            end=pl.col("end") + cluster_bp
        )
        url = url_template.format(study_id=study_id, dataset_id=dataset_id)
        with pysam.TabixFile(url) as tabix:
            contigs = set(tabix.contigs)  # some datasets omit chromosomes (e.g. X): not covered
            for chrom, start, end in merge_regions(regions).rows():
                if chrom not in contigs:
                    continue
                for raw in tabix.fetch(chrom, start - 1, end, parser=pysam.asTuple()):
                    parsed = _parse(tuple(raw))
                    key = (parsed["gene_id"], parsed["pos"], parsed["ref"], parsed["alt"])
                    if key in wanted:
                        rows.append(
                            {"variant_key": wanted[key], "dataset_id": dataset_id, **parsed}
                        )
    schema = {
        "variant_key": pl.Utf8, "dataset_id": pl.Utf8, "chrom": pl.Utf8, "pos": pl.Int64,
        "ref": pl.Utf8, "alt": pl.Utf8, "gene_id": pl.Utf8, "molecular_trait_id": pl.Utf8,
        "beta": pl.Float64, "se": pl.Float64, "pvalue": pl.Float64, "maf": pl.Float64,
        "an": pl.Int64,
    }  # fmt: skip
    table = pl.DataFrame(rows, schema=schema)
    return (
        table.sort("pvalue", nulls_last=True)
        .unique(["variant_key", "gene_id", "dataset_id"], keep="first")
        .join(
            selection.select(
                "gene_id",
                "dataset_id",
                "quant_method",
                "tissue_curie",
                "tissue_label",
                "sample_size",
            ),
            on=["gene_id", "dataset_id"],
        )
        .sort("gene_id", "variant_key", "dataset_id")
    )


def with_full_sumstats(
    selection: pl.DataFrame, url_template: str, client: httpx.Client
) -> tuple[pl.DataFrame, list[str]]:
    """Keep datasets that publish full summary statistics; return the dropped dataset IDs.

    Some datasets publish only filtered statistics, which cannot show that a variant was tested.
    A 404 drops the dataset; any other failure raises (a retry, never a silent gap).
    """
    missing = []
    for dataset_id, study_id in selection.select("dataset_id", "study_id").unique().rows():
        url = url_template.format(study_id=study_id, dataset_id=dataset_id)
        response = client.head(url)
        if response.status_code == 404:
            missing.append(dataset_id)
        else:
            response.raise_for_status()
    return selection.filter(~pl.col("dataset_id").is_in(missing)), sorted(missing)
