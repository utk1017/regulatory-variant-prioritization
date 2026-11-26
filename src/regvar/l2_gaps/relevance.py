"""Is an evidence context relevant to the disease of the variant's gene?

A context is judged by its UBERON / CL term: tissues directly, cell lines through their curated
human proxy (context_map.tsv). It is relevant when that term is related (is_a / part_of, either
direction) to one of the disease's curated contexts; the best matching relevance (primary over
secondary) is kept. Context-free modalities (conservation, GWAS, population) are always relevant.
"""

from __future__ import annotations

import polars as pl

from regvar.ontology import Ontology
from regvar.schema import MODALITIES

NONE = "none"
NOT_APPLICABLE = "not_applicable"


def annotate(
    evidence: pl.DataFrame,
    gene_contexts: pl.DataFrame,
    context_map: pl.DataFrame,
    ontology: Ontology,
) -> pl.DataFrame:
    """Add ``relevance`` (primary / secondary / none / not_applicable) and boolean ``relevant``.

    ``gene_contexts`` has gene_id, context_curie, relevance (from the curated disease map).
    """
    proxies = dict(
        context_map.select("context_curie", "human_proxy_curie").unique("context_curie").rows()
    )
    by_gene: dict[str, list[tuple[str, str]]] = {}
    for gene_id, curie, relevance in gene_contexts.select(
        "gene_id", "context_curie", "relevance"
    ).iter_rows():
        by_gene.setdefault(gene_id, []).append((curie, relevance))

    def judge(gene_id: str, context: str | None) -> str:
        term = proxies.get(context, context) if context else None
        if not term:
            return NONE
        matches = {rel for curie, rel in by_gene.get(gene_id, []) if ontology.related(term, curie)}
        return "primary" if "primary" in matches else "secondary" if matches else NONE

    pairs = evidence.select("gene_id", "context_curie").unique()
    judged = pairs.with_columns(
        context_relevance=pl.Series(
            [judge(gene, context) for gene, context in pairs.rows()], dtype=pl.Utf8
        )
    )
    contextual = [name for name, spec in MODALITIES.items() if spec.context_specific]
    return (
        evidence.join(judged, on=["gene_id", "context_curie"], how="left", nulls_equal=True)
        .with_columns(
            relevance=pl.when(~pl.col("modality").is_in(contextual))
            .then(pl.lit(NOT_APPLICABLE))
            .when(pl.col("context_curie").is_null())
            .then(pl.lit(NOT_APPLICABLE))  # absent rows: nothing to judge
            .otherwise(pl.col("context_relevance"))
        )
        .with_columns(relevant=pl.col("relevance") != NONE)
        .drop("context_relevance")
    )
