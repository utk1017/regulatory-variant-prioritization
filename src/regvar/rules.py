"""Provenance and missingness rules for EvidenceRecord tables.

These encode the agreed semantics that every layer relies on:

* ``tested_null`` only when there is evidence the variant was actually tested; "not in the
  source" is ``absent`` with a reason.
* ``absent`` always carries a reason; ``query_failed`` means "retry", never a biological gap.
* A record's source type is fixed by its modality, so AlphaGenome output can never pass as an
  experimental measurement and population frequency can never enter the model.
* Context-specific results name their context; computational results state how well that
  context matches.
"""

from __future__ import annotations

from dataclasses import dataclass

import polars as pl

from regvar.schema import (
    EVIDENCE_COLUMNS,
    GAP_REASONS,
    MODALITIES,
    AbsenceReason,
    Resolution,
    SourceType,
    Status,
)

_status = pl.col("status")
_reason = pl.col("absence_reason")
_modality = pl.col("modality")


def _expected(attribute: str) -> pl.Expr:
    mapping = {name: getattr(spec, attribute).value for name, spec in MODALITIES.items()}
    return _modality.replace_strict(mapping, default=None, return_dtype=pl.Utf8)


def _context_specific() -> pl.Expr:
    names = [name for name, spec in MODALITIES.items() if spec.context_specific]
    return _modality.is_in(names)


def _outside_unit_interval(column: str) -> pl.Expr:
    return pl.col(column).is_not_null() & ((pl.col(column) < 0) | (pl.col(column) > 1))


# (rule name, explanation, expression selecting the violating rows)
RULES: tuple[tuple[str, str, pl.Expr], ...] = (
    (
        "known_modality",
        "modality must be registered in schema.MODALITIES",
        ~_modality.is_in(list(MODALITIES)),
    ),
    (
        "known_status",
        "status must be a schema.Status value",
        ~_status.is_in([s.value for s in Status]),
    ),
    (
        "known_absence_reason",
        "absence_reason must be a schema.AbsenceReason value",
        _reason.is_not_null() & ~_reason.is_in([r.value for r in AbsenceReason]),
    ),
    (
        "absent_iff_reason",
        "absent rows need an absence_reason; present rows must not have one",
        ((_status == Status.ABSENT.value) & _reason.is_null())
        | ((_status != Status.ABSENT.value) & _reason.is_not_null()),
    ),
    (
        "tested_null_needs_test",
        "tested_null requires evidence of testing (pvalue, se or power)",
        (_status == Status.TESTED_NULL.value)
        & pl.col("pvalue").is_null()
        & pl.col("se").is_null()
        & pl.col("power").is_null(),
    ),
    (
        "source_type_fixed_by_modality",
        "source_type must equal the modality's registered source type",
        pl.col("source_type") != _expected("source_type"),
    ),
    (
        "resolution_fixed_by_modality",
        "resolution must equal the modality's registered resolution",
        pl.col("resolution") != _expected("resolution"),
    ),
    (
        "element_records_name_element",
        "present element-resolution results need an element_id",
        (pl.col("resolution") == Resolution.ELEMENT.value)
        & (_status != Status.ABSENT.value)
        & pl.col("element_id").is_null(),
    ),
    (
        "context_specific_results_name_context",
        "present results of context-specific modalities need a context_curie",
        _context_specific() & (_status != Status.ABSENT.value) & pl.col("context_curie").is_null(),
    ),
    (
        "computed_context_states_match",
        "present computational, context-specific rows need a match_quality",
        _context_specific()
        & (pl.col("source_type") == SourceType.COMPUTATIONAL.value)
        & (_status != Status.ABSENT.value)
        & pl.col("match_quality").is_null(),
    ),
    (
        "probabilities_in_unit_interval",
        "pvalue, pip and power must lie in [0, 1]",
        _outside_unit_interval("pvalue")
        | _outside_unit_interval("pip")
        | _outside_unit_interval("power"),
    ),
    (
        "positive_standard_error",
        "se must be > 0 when given",
        pl.col("se").is_not_null() & (pl.col("se") <= 0),
    ),
    (
        "positive_sample_size",
        "n must be > 0 when given",
        pl.col("n").is_not_null() & (pl.col("n") <= 0),
    ),
)


@dataclass(frozen=True)
class Violation:
    rule: str
    explanation: str
    n_rows: int
    examples: tuple[str, ...]

    def __str__(self) -> str:
        shown = ", ".join(self.examples)
        return f"{self.rule}: {self.explanation} ({self.n_rows} rows, e.g. {shown})"


class EvidenceRuleError(ValueError):
    def __init__(self, violations: list[Violation]) -> None:
        self.violations = violations
        super().__init__("EvidenceRecord rule violations:\n  " + "\n  ".join(map(str, violations)))


def find_violations(evidence: pl.DataFrame, max_examples: int = 3) -> list[Violation]:
    missing = set(EVIDENCE_COLUMNS) - set(evidence.columns)
    if missing:
        raise ValueError(f"Not an EvidenceRecord table; missing columns: {sorted(missing)}")
    violations = []
    for name, explanation, selector in RULES:
        bad = evidence.filter(selector.fill_null(False))
        if bad.height:
            examples = tuple(
                f"{row['variant_key']}/{row['modality']}"
                for row in bad.head(max_examples).rows(named=True)
            )
            violations.append(Violation(name, explanation, bad.height, examples))
    return violations


def validate_evidence(evidence: pl.DataFrame) -> pl.DataFrame:
    """Return the table unchanged if it satisfies every rule, otherwise raise."""
    violations = find_violations(evidence)
    if violations:
        raise EvidenceRuleError(violations)
    return evidence


def is_gap() -> pl.Expr:
    """Rows that are genuine evidence gaps (eligible for computational completion)."""
    return (_status == Status.ABSENT.value) & _reason.is_in(sorted(r.value for r in GAP_REASONS))


def aggregate_status(
    evidence: pl.DataFrame,
    keys: tuple[str, ...] = (
        "variant_key",
        "gene_id",
        "modality",
    ),
) -> pl.DataFrame:
    """Collapse records to one status per (variant, gene, modality).

    Requires a boolean ``relevant`` column (is the record's context relevant to the disease?).
    Precedence: relevant positive > relevant tested-null > absent. An absent aggregate takes
    the most actionable reason: query_failed (retry) > wrong_context (tested, but only in
    irrelevant contexts) > untestable > not_covered.
    """
    if "relevant" not in evidence.columns:
        raise ValueError("aggregate_status needs a boolean 'relevant' column")
    tested = _status != Status.ABSENT.value
    relevant = pl.col("relevant")
    flags = evidence.group_by(list(keys)).agg(
        any_positive=((_status == Status.OBSERVED_POSITIVE.value) & relevant).any(),
        any_null=((_status == Status.TESTED_NULL.value) & relevant).any(),
        any_failed=(_reason == AbsenceReason.QUERY_FAILED.value).any(),
        any_wrong_context=(
            (tested & ~relevant) | (_reason == AbsenceReason.WRONG_CONTEXT.value)
        ).any(),
        any_untestable=(_reason == AbsenceReason.UNTESTABLE.value).any(),
    )
    present = pl.col("any_positive") | pl.col("any_null")
    return flags.select(
        *keys,
        status=pl.when(pl.col("any_positive"))
        .then(pl.lit(Status.OBSERVED_POSITIVE.value))
        .when(pl.col("any_null"))
        .then(pl.lit(Status.TESTED_NULL.value))
        .otherwise(pl.lit(Status.ABSENT.value)),
        absence_reason=pl.when(present)
        .then(pl.lit(None, dtype=pl.Utf8))
        .when(pl.col("any_failed"))
        .then(pl.lit(AbsenceReason.QUERY_FAILED.value))
        .when(pl.col("any_wrong_context"))
        .then(pl.lit(AbsenceReason.WRONG_CONTEXT.value))
        .when(pl.col("any_untestable"))
        .then(pl.lit(AbsenceReason.UNTESTABLE.value))
        .otherwise(pl.lit(AbsenceReason.NOT_COVERED.value)),
    )
