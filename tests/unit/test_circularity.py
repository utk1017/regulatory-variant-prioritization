from __future__ import annotations

import polars as pl

from regvar.config import CircularityConfig
from regvar.l0_intake.circularity import circularity_flags


def test_flags_mpra_citations_and_evidence_text() -> None:
    ids = pl.Series(["1", "2", "3", "4"])
    citations = pl.DataFrame({"clinvar_id": ["1", "2"], "pmid": ["31395865", "99999999"]})
    submissions = pl.DataFrame(
        {
            "clinvar_id": ["2", "3", "3", "4"],
            "text": [
                "Reduced activity in a luciferase reporter assay (PS3_supporting).",
                "Variant is conserved; in silico tools predict damage.",
                "Observed in affected sibling.",
                "Massively-parallel screens were not consulted.",  # hyphen: no MPRA match
            ],
        }
    )
    flags = circularity_flags(ids, citations, submissions, CircularityConfig()).sort("clinvar_id")
    assert flags.rows() == [
        ("1", True, False, False),
        ("2", False, True, False),
        ("3", False, False, True),
        ("4", False, False, False),
    ]


def test_word_boundaries_avoid_false_hits() -> None:
    no_citations = pl.DataFrame(schema={"clinvar_id": pl.Utf8, "pmid": pl.Utf8})
    submissions = pl.DataFrame({"clinvar_id": ["1"], "text": ["PS30 and BP40 are not codes"]})
    flags = circularity_flags(pl.Series(["1"]), no_citations, submissions, CircularityConfig())
    assert flags.row(0) == ("1", False, False, False)
