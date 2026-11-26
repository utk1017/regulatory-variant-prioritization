from __future__ import annotations

import pytest

from regvar.schema import (
    EVIDENCE_COLUMNS,
    MODALITIES,
    Latent,
    SourceType,
    computational_fillers,
    empty_evidence,
    evidence_frame,
)


def test_gap_fillers_are_computational_and_fill_only_lab_modalities() -> None:
    for name, fills in computational_fillers().items():
        assert MODALITIES[name].source_type is SourceType.COMPUTATIONAL
        for lab in fills:
            assert MODALITIES[lab].source_type is SourceType.EXPERIMENTAL
            assert MODALITIES[lab].latent is MODALITIES[name].latent


def test_population_frequency_never_enters_the_model() -> None:
    assert not MODALITIES["population_af"].in_model
    assert all(spec.in_model for name, spec in MODALITIES.items() if name != "population_af")


def test_conservation_is_computational_and_not_a_gap_filler() -> None:
    spec = MODALITIES["conservation"]
    assert spec.source_type is SourceType.COMPUTATIONAL
    assert spec.latent is Latent.CONSTRAINT
    assert spec.fills == ()


def test_evidence_frame_has_exact_schema() -> None:
    frame = empty_evidence()
    assert dict(frame.schema) == EVIDENCE_COLUMNS
    assert frame.height == 0


def test_unknown_fields_are_rejected() -> None:
    with pytest.raises(ValueError, match="Unknown EvidenceRecord field"):
        evidence_frame([{"variant_key": "1-1-A-C", "colour": "blue"}])
