"""ClinVar VCF (GRCh38): germline classifications for SNVs.

Labels are assigned conservatively from CLNSIG. Every term in the classification must belong to
one family, otherwise the variant gets no label:
- pathogenic: Pathogenic / Likely pathogenic;
- benign: Benign / Likely benign;
- vus: Uncertain significance.

Records mixing families, conflicting records, risk-factor / low-penetrance / association terms and
somatic-only records get no label.
"""

from __future__ import annotations

import gzip
from itertools import takewhile
from pathlib import Path

import duckdb
import polars as pl

from regvar.genome import chrom_expr, variant_key_expr
from regvar.schema import Label

REVIEW_STARS: dict[str, int] = {
    "practice_guideline": 4,
    "reviewed_by_expert_panel": 3,
    "criteria_provided,_multiple_submitters,_no_conflicts": 2,
    "criteria_provided,_single_submitter": 1,
    "criteria_provided,_conflicting_classifications": 1,
}
PATHOGENIC = frozenset({"Pathogenic", "Likely_pathogenic", "Pathogenic/Likely_pathogenic"})
BENIGN = frozenset({"Benign", "Likely_benign", "Benign/Likely_benign"})
STRICT_PATHOGENIC = frozenset({"Pathogenic"})
STRICT_BENIGN = frozenset({"Benign"})
VUS = "vus"
_SOMATIC_ONLY = 2  # ClinVar ORIGIN bit flag
DUCKDB_MEMORY = "2GB"  # keep well inside WSL's memory so nothing spills to swap

_SELECT = """
SELECT CHROM AS chrom, POS AS pos, ID AS clinvar_id, REF AS ref, ALT AS alt,
       regexp_extract(INFO, 'ALLELEID=([^;]+)', 1)  AS allele_id,
       regexp_extract(INFO, 'CLNSIG=([^;]+)', 1)    AS clnsig,
       regexp_extract(INFO, 'CLNREVSTAT=([^;]+)', 1) AS review_status,
       regexp_extract(INFO, 'GENEINFO=([^;]+)', 1)  AS geneinfo,
       regexp_extract(INFO, 'MC=([^;]+)', 1)        AS mc,
       regexp_extract(INFO, 'ORIGIN=([^;]+)', 1)    AS origin,
       regexp_extract(INFO, 'CLNDISDB=([^;]+)', 1)  AS disease_ids,
       regexp_extract(INFO, 'CLNDN=([^;]+)', 1)     AS disease_names
FROM read_csv($path, delim='	', header=false, skip=$skip, quote='', escape='',
              columns={'CHROM': 'VARCHAR', 'POS': 'BIGINT', 'ID': 'VARCHAR', 'REF': 'VARCHAR',
                       'ALT': 'VARCHAR', 'QUAL': 'VARCHAR', 'FILTER': 'VARCHAR',
                       'INFO': 'VARCHAR'})
WHERE REF IN ('A', 'C', 'G', 'T') AND ALT IN ('A', 'C', 'G', 'T')
"""
# Pre-filters evaluated inside DuckDB so unneeded records never reach Python memory.
_CLASSIFIED = (
    "regexp_matches(clnsig, "
    "'^(Pathogenic|Likely_pathogenic|Benign|Likely_benign|Uncertain_significance)')"
)
# Keeps records with no consequence or any non-coding consequence; drops purely coding ones.
_NONCODING = (
    "(mc = '' OR regexp_matches(mc, '(5_prime_UTR|3_prime_UTR|intron|upstream|downstream|"
    "non-coding|splice_region|regulatory|intergenic|TF_binding)'))"
)


def _query(*, classified_only: bool, min_review_stars: int, noncoding_only: bool) -> str:
    conditions = ["TRUE"]
    if classified_only:
        conditions.append(_CLASSIFIED)
    if min_review_stars > 0:
        statuses = sorted(s for s, stars in REVIEW_STARS.items() if stars >= min_review_stars)
        conditions.append("review_status IN (" + ", ".join(f"'{s}'" for s in statuses) + ")")
    if noncoding_only:
        conditions.append(_NONCODING)
    return f"WITH records AS ({_SELECT}) SELECT * FROM records WHERE {' AND '.join(conditions)}"


def _all_terms_in(family: frozenset[str] | set[str]) -> pl.Expr:
    # "|" separates secondary terms; "," appears in modifiers such as "Pathogenic,_low_penetrance".
    terms = pl.col("clnsig").str.replace_all(",", "|").str.split("|")
    return terms.list.eval(pl.element().is_in(sorted(family))).list.all()


def _label(include_likely: bool) -> pl.Expr:
    pathogenic = PATHOGENIC if include_likely else STRICT_PATHOGENIC
    benign = BENIGN if include_likely else STRICT_BENIGN
    return (
        pl.when(_all_terms_in(pathogenic))
        .then(pl.lit(Label.PATHOGENIC.value))
        .when(_all_terms_in(benign))
        .then(pl.lit(Label.BENIGN.value))
        .when(_all_terms_in({"Uncertain_significance"}))
        .then(pl.lit(VUS))
        .otherwise(None)
    )


def _header_lines(path: Path) -> int:
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        return sum(1 for _ in takewhile(lambda line: line.startswith("#"), handle))


def parse(
    path: Path,
    *,
    include_likely: bool = True,
    classified_only: bool = False,
    min_review_stars: int = 0,
    noncoding_only: bool = False,
) -> pl.DataFrame:
    """One row per ClinVar SNV record, optionally pre-filtered inside DuckDB.

    ``classified_only`` keeps records whose CLNSIG starts with a P/LP, B/LB or VUS term;
    ``noncoding_only`` drops records whose every molecular consequence is coding.

    Columns: variant_key, chrom, pos, ref, alt, clinvar_id, allele_id, clnsig, label
    (pathogenic / benign / vus / null), review_status, review_stars, gene_symbols, consequences,
    somatic_only, disease_ids, disease_names.
    """
    with duckdb.connect(config={"memory_limit": DUCKDB_MEMORY}) as connection:
        query = _query(
            classified_only=classified_only,
            min_review_stars=min_review_stars,
            noncoding_only=noncoding_only,
        )
        relation = connection.sql(query, params={"path": str(path), "skip": _header_lines(path)})
        table: pl.DataFrame = relation.pl()
    return (
        table.with_columns(chrom=chrom_expr())
        .with_columns(
            variant_key=variant_key_expr(),
            label=_label(include_likely),
            review_stars=pl.col("review_status").replace_strict(
                REVIEW_STARS, default=0, return_dtype=pl.Int64
            ),
            gene_symbols=pl.col("geneinfo")
            .str.split("|")
            .list.eval(pl.element().str.split(":").list.first())
            .list.drop_nulls(),
            consequences=pl.col("mc")
            .str.split(",")
            .list.eval(pl.element().str.split("|").list.last())
            .list.drop_nulls(),
            somatic_only=pl.col("origin").cast(pl.Int64, strict=False) == _SOMATIC_ONLY,
        )
        .select(
            "variant_key",
            "chrom",
            "pos",
            "ref",
            "alt",
            "clinvar_id",
            "allele_id",
            "clnsig",
            "label",
            "review_status",
            "review_stars",
            "gene_symbols",
            "consequences",
            "somatic_only",
            "disease_ids",
            "disease_names",
        )
    )


def parse_citations(path: Path, clinvar_ids: list[str] | None = None) -> pl.DataFrame:
    """PubMed citations per ClinVar variation (lazily filtered). Columns: clinvar_id, pmid."""
    lazy = pl.scan_csv(path, separator="\t", infer_schema=False, quote_char=None).filter(
        pl.col("citation_source") == "PubMed"
    )
    if clinvar_ids is not None:
        lazy = lazy.filter(pl.col("VariationID").is_in(clinvar_ids))
    return (
        lazy.select(clinvar_id=pl.col("VariationID"), pmid=pl.col("citation_id")).unique().collect()
    )


_SUBMISSIONS = """
SELECT "#VariationID" AS clinvar_id,
       concat_ws(' ', nullif(Description, '-'), nullif(ExplanationOfInterpretation, '-')) AS text
FROM read_csv($path, delim='\t', header=true, skip=$skip, quote='', escape='',
              all_varchar=true, null_padding=true)
WHERE "#VariationID" IN (SELECT unnest($ids))
"""


def parse_submissions(path: Path, clinvar_ids: list[str]) -> pl.DataFrame:
    """Submitter free text for the given variations. Columns: clinvar_id, text."""
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        header_at = next(i for i, line in enumerate(handle) if line.startswith("#VariationID\t"))
    with duckdb.connect(config={"memory_limit": DUCKDB_MEMORY}) as connection:
        relation = connection.sql(
            _SUBMISSIONS, params={"path": str(path), "skip": header_at, "ids": clinvar_ids}
        )
        table: pl.DataFrame = relation.pl()
    return table.filter(pl.col("text").str.len_chars() > 0)
