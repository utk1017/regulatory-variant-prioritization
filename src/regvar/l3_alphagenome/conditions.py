"""Map evidence contexts (UBERON / CL / EFO CURIEs) to AlphaGenome 2 conditions.

AlphaGenome 2 predicts for a fixed list of conditions: single ontology terms ("CL:0000182") and
cell types within a tissue ("UBERON:0002371_CL:0000765"). A context maps to the condition with
the same term automatically. Anything else (a cell type available only within tissues, a context
AlphaGenome lacks, or an exact term whose tracks are unusable) is mapped in the curated table
``alphagenome_conditions.tsv``, which also records the match quality. Contexts in neither stay
unscored (absent: not_covered).

Each condition's track for each output is ``observed`` (real training data), ``imputed_supported``
or ``imputed_exploratory``. Exploratory tracks are never used (decided 2026-11-23). Splicing
outputs are observed in few conditions and exploratory everywhere else, so a gene whose own
conditions have no usable splicing tracks gets a fallback: the nearest tissue that has them.
"""

from __future__ import annotations

from collections.abc import Iterable
from enum import StrEnum
from pathlib import Path

import polars as pl

from regvar.ontology import Ontology
from regvar.schema import MatchQuality

# AlphaGenome output type -> its column in the supported-conditions table.
OUTPUT_COLUMNS: dict[str, str] = {
    "DNASE": "dnase",
    "ATAC": "atac",
    "CAGE": "cage",
    "RNA_SEQ": "rna_seq",
    "SPLICE_SITES": "splice_sites",
    "SPLICE_SITE_USAGE": "splice_site_usage",
    "SPLICE_JUNCTIONS": "splice_junctions",
}

# Which outputs each AlphaGenome modality reads (polyadenylation is scored on RNA-seq tracks).
MODALITY_OUTPUTS: dict[str, tuple[str, ...]] = {
    "alphagenome_activity": ("DNASE", "ATAC", "CAGE"),
    "alphagenome_expression": ("RNA_SEQ",),
    "alphagenome_splicing": ("SPLICE_SITES", "SPLICE_SITE_USAGE", "SPLICE_JUNCTIONS"),
}


class Imputation(StrEnum):
    OBSERVED = "observed"
    SUPPORTED = "imputed_supported"
    EXPLORATORY = "imputed_exploratory"


USABLE = (Imputation.OBSERVED.value, Imputation.SUPPORTED.value)
CURATED_COLUMNS = (
    "context_curie",
    "context_label",
    "condition",
    "condition_label",
    "match_quality",
    "rationale",
)
_QUALITY_ORDER = [q.value for q in MatchQuality]  # exact < parent < proxy < none


def worst_quality(*qualities: str | None) -> str:
    """The weakest of several match qualities (a missing one counts as ``none``)."""
    return max((q or MatchQuality.NONE.value for q in qualities), key=_QUALITY_ORDER.index)


def usable(supported: pl.DataFrame, modality: str) -> pl.Expr:
    """True where a condition has at least one usable track for the modality's outputs."""
    columns = [OUTPUT_COLUMNS[output] for output in MODALITY_OUTPUTS[modality]]
    return pl.any_horizontal(pl.col(c).is_in(USABLE) for c in columns if c in supported.columns)


def load_curated(path: Path, supported: pl.DataFrame) -> pl.DataFrame:
    """Read and validate the curated context -> condition table."""
    table = pl.read_csv(path, separator="\t", infer_schema_length=0).with_columns(
        pl.all().fill_null("")
    )
    if tuple(table.columns) != CURATED_COLUMNS:
        raise ValueError(f"{path}: columns must be {CURATED_COLUMNS}")
    bad_quality = table.filter(~pl.col("match_quality").is_in(_QUALITY_ORDER))
    if bad_quality.height:
        raise ValueError(
            f"{path}: invalid match_quality for {bad_quality['context_curie'].to_list()}"
        )
    inconsistent = table.filter(
        (pl.col("condition") == "") != (pl.col("match_quality") == MatchQuality.NONE.value)
    )
    if inconsistent.height:
        raise ValueError(
            f"{path}: an empty condition goes with match_quality none, and only then: "
            f"{inconsistent['context_curie'].to_list()}"
        )
    unknown = set(table.filter(pl.col("condition") != "")["condition"]) - set(
        supported["condition"]
    )
    if unknown:
        raise ValueError(f"{path}: conditions AlphaGenome does not offer: {sorted(unknown)}")
    duplicated = table.filter(pl.col("context_curie").is_duplicated())
    if duplicated.height:
        raise ValueError(f"{path}: duplicate contexts {duplicated['context_curie'].to_list()}")
    return table


def match(contexts: Iterable[str], supported: pl.DataFrame, curated: pl.DataFrame) -> pl.DataFrame:
    """One row per context: context_curie, condition (null when unmatched), match_quality, how.

    A curated row wins over an exact match, so the table can also redirect exact terms whose
    tracks are unusable.
    """
    offered = set(supported["condition"])
    chosen = {row["context_curie"]: row for row in curated.iter_rows(named=True)}
    rows = []
    for context in sorted(set(contexts)):
        if context in chosen:
            row = chosen[context]
            rows.append((context, row["condition"] or None, row["match_quality"], "curated"))
        elif context in offered:
            rows.append((context, context, MatchQuality.EXACT.value, "exact"))
        else:
            rows.append((context, None, MatchQuality.NONE.value, "unmatched"))
    return pl.DataFrame(
        rows,
        schema={
            "context_curie": pl.Utf8,
            "condition": pl.Utf8,
            "match_quality": pl.Utf8,
            "how": pl.Utf8,
        },
        orient="row",
    )


def _tissue_part(condition: str) -> str | None:
    """The tissue of a cell-type-within-tissue condition ("UBERON:X_CL:Y" -> "UBERON:X")."""
    return condition.split("_", 1)[0] if "_" in condition else None


def splicing_fallback(
    gene_contexts: pl.DataFrame,
    matched: pl.DataFrame,
    supported: pl.DataFrame,
    ontology: Ontology,
    expression: pl.DataFrame | None = None,
    max_levels: int = 4,
) -> pl.DataFrame:
    """A splicing condition for genes none of whose own conditions has usable splicing tracks.

    1. Ontology walk: from each context (primary first) and its condition, through the tissue of
       a composite condition, then up is_a / part_of ancestors one level at a time; the first
       level with a usable single-term condition wins (tissues before cell types).
    2. Expression: otherwise the GTEx tissue where the gene is most expressed, among tissues
       with usable splicing tracks. ``expression`` has gene_id, uberon, tpm.

    ``gene_contexts`` has gene_id, context_curie, relevance. Returns gene_id, condition,
    from_context, match_quality (at best ``parent`` for the walk, ``proxy`` for expression).
    """
    splice_ok = set(supported.filter(usable(supported, "alphagenome_splicing"))["condition"])
    single = {c for c in splice_ok if "_" not in c}
    to_condition = dict(matched.select("context_curie", "condition").rows())
    quality = dict(matched.select("context_curie", "match_quality").rows())
    best_tissue: dict[str, str] = {}
    if expression is not None:
        ranked = expression.filter(pl.col("uberon").is_in(list(single)) & (pl.col("tpm") > 0))
        top = ranked.sort("tpm", descending=True).unique("gene_id", keep="first")
        best_tissue = dict(top.select("gene_id", "uberon").rows())
    rows = []
    ordered = gene_contexts.sort("gene_id", pl.col("relevance") != "primary", "context_curie")
    for (gene_id,), group in ordered.group_by("gene_id", maintain_order=True):
        contexts = group["context_curie"].to_list()
        if any(to_condition.get(c) in splice_ok for c in contexts):
            continue
        found = None
        for context in contexts:
            condition = to_condition.get(context) or ""
            level = {t for t in (context, condition, _tissue_part(condition)) if t and "_" not in t}
            for _ in range(max_levels + 1):
                hits = sorted(level & single, key=lambda t: (not t.startswith("UBERON:"), t))
                if hits:
                    walked = worst_quality(quality.get(context), MatchQuality.PARENT.value)
                    found = (hits[0], context, walked)
                    break
                level = {p for term in level for p in ontology.parents(term)}
                if not level:
                    break
            if found:
                break
        if not found and gene_id in best_tissue:
            found = (best_tissue[gene_id], "gtex:max_tpm", MatchQuality.PROXY.value)
        if found:
            rows.append((gene_id, *found))
    return pl.DataFrame(
        rows,
        schema={
            "gene_id": pl.Utf8,
            "condition": pl.Utf8,
            "from_context": pl.Utf8,
            "match_quality": pl.Utf8,
        },
        orient="row",
    )
