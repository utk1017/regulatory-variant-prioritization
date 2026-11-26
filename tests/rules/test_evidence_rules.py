from __future__ import annotations

import polars as pl
import pytest
from hypothesis import given
from hypothesis import strategies as st

from regvar.rules import (
    EvidenceRuleError,
    aggregate_status,
    find_violations,
    is_gap,
    validate_evidence,
)
from regvar.schema import evidence_frame
from tests.helpers import record


def broken(*rows: dict) -> set[str]:
    return {v.rule for v in find_violations(evidence_frame(list(rows)))}


def test_valid_record_passes() -> None:
    frame = evidence_frame([record()])
    assert validate_evidence(frame) is frame


def test_violations_raise_with_rule_names() -> None:
    with pytest.raises(EvidenceRuleError, match="absent_iff_reason"):
        validate_evidence(evidence_frame([record(status="absent")]))


@pytest.mark.parametrize(
    ("row", "rule"),
    [
        (record(status="absent"), "absent_iff_reason"),
        (record(absence_reason="not_covered"), "absent_iff_reason"),
        (record(status="tested_null", pvalue=None, se=None), "tested_null_needs_test"),
        (record(modality="telepathy"), "known_modality"),
        (record(status="maybe"), "known_status"),
        (record(status="absent", absence_reason="lost"), "known_absence_reason"),
        (record(resolution="element"), "resolution_fixed_by_modality"),
        (record(context_curie=None), "context_specific_results_name_context"),
        (record(pvalue=1.5), "probabilities_in_unit_interval"),
        (record(se=0.0), "positive_standard_error"),
        (record(n=0), "positive_sample_size"),
    ],
)
def test_each_rule_fires(row: dict, rule: str) -> None:
    assert rule in broken(row)


def test_alphagenome_can_never_pass_as_experimental() -> None:
    row = record(modality="alphagenome_activity", source_type="experimental", match_quality="exact")
    assert "source_type_fixed_by_modality" in broken(row)


def test_population_frequency_is_population_typed() -> None:
    row = record(modality="population_af", source_type="experimental", context_curie=None, se=None)
    assert "source_type_fixed_by_modality" in broken(row)


def test_computed_context_needs_match_quality() -> None:
    row = record(modality="alphagenome_expression", source_type="computational")
    assert "computed_context_states_match" in broken(row)


def test_element_records_name_their_element() -> None:
    row = record(modality="crispr", resolution="element")
    assert "element_records_name_element" in broken(row)
    assert "element_records_name_element" not in broken(
        record(modality="crispr", resolution="element", element_id="EH38E0000001")
    )


def test_absent_rows_need_no_measurement() -> None:
    row = record(
        status="absent",
        absence_reason="not_covered",
        effect=None,
        se=None,
        pvalue=None,
        context_curie=None,
    )
    assert broken(row) == set()


@given(
    pvalue=st.none() | st.floats(0, 1),
    se=st.none() | st.floats(1e-6, 10),
    power=st.none() | st.floats(0, 1),
)
def test_tested_null_iff_some_evidence_of_testing(
    pvalue: float | None, se: float | None, power: float | None
) -> None:
    row = record(status="tested_null", effect=0.0, pvalue=pvalue, se=se, power=power)
    tested = any(v is not None for v in (pvalue, se, power))
    assert ("tested_null_needs_test" in broken(row)) is (not tested)


def test_query_failure_is_never_a_gap() -> None:
    frame = evidence_frame(
        [
            record(status="absent", absence_reason=reason, effect=None, se=None, pvalue=None)
            for reason in ("untestable", "not_covered", "wrong_context", "query_failed")
        ]
    )
    gaps = frame.select(is_gap()).to_series().to_list()
    assert gaps == [True, True, True, False]


def _aggregate(rows: list[dict], relevant: list[bool]) -> dict:
    frame = evidence_frame(rows).with_columns(relevant=pl.Series(relevant))
    result = aggregate_status(frame)
    assert result.height == 1
    return result.row(0, named=True)


def _absent(reason: str) -> dict:
    return record(status="absent", absence_reason=reason, effect=None, se=None, pvalue=None)


def test_relevant_positive_beats_null_and_absent() -> None:
    rows = [record(), record(status="tested_null"), _absent("not_covered")]
    out = _aggregate(rows, [True, True, True])
    assert (out["status"], out["absence_reason"]) == ("observed_positive", None)


def test_relevant_null_beats_absent() -> None:
    out = _aggregate([record(status="tested_null"), _absent("query_failed")], [True, True])
    assert (out["status"], out["absence_reason"]) == ("tested_null", None)


def test_results_only_in_irrelevant_contexts_are_wrong_context() -> None:
    out = _aggregate([record(), _absent("not_covered")], [False, True])
    assert (out["status"], out["absence_reason"]) == ("absent", "wrong_context")


def test_query_failure_takes_precedence_among_absences() -> None:
    out = _aggregate([_absent("not_covered"), _absent("query_failed")], [True, True])
    assert out["absence_reason"] == "query_failed"


def test_untestable_beats_not_covered() -> None:
    out = _aggregate([_absent("not_covered"), _absent("untestable")], [True, True])
    assert out["absence_reason"] == "untestable"


def test_absent_element_records_need_no_element() -> None:
    row = record(
        modality="crispr",
        resolution="element",
        status="absent",
        absence_reason="not_covered",
        effect=None,
        se=None,
        pvalue=None,
        context_curie=None,
    )
    assert "element_records_name_element" not in broken(row)
