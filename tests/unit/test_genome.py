from __future__ import annotations

from pathlib import Path

import polars as pl
import pysam
import pytest

from regvar.genome import (
    SNV,
    FastaReference,
    is_snv_expr,
    normalise_chrom,
    orient_effect,
    ref_mismatches,
    variant_key_expr,
)


@pytest.mark.parametrize(
    ("raw", "expected"), [("chr11", "11"), ("X", "X"), ("chrMT", "M"), (7, "7")]
)
def test_normalise_chrom(raw: str | int, expected: str) -> None:
    assert normalise_chrom(raw) == expected


def test_normalise_chrom_rejects_unknown() -> None:
    with pytest.raises(ValueError):
        normalise_chrom("chrUn_gl000220")


def test_snv_key_roundtrip() -> None:
    snv = SNV("chr11", 5227002, "t", "c")
    assert snv.key == "11-5227002-T-C"
    assert SNV.from_key(snv.key) == snv


@pytest.mark.parametrize(("ref", "alt"), [("A", "A"), ("AT", "A"), ("A", "N"), ("", "C")])
def test_non_snvs_are_rejected(ref: str, alt: str) -> None:
    with pytest.raises(ValueError):
        SNV("1", 100, ref, alt)


def test_vectorised_keys_match_scalar_keys() -> None:
    frame = pl.DataFrame(
        {
            "chrom": ["chr11", "X", "MT", "1"],
            "pos": [5227002, 10, 3, 5],
            "ref": ["t", "G", "A", "AT"],
            "alt": ["c", "A", "G", "A"],
        }
    )
    snvs = frame.filter(is_snv_expr())
    keys = snvs.select(variant_key_expr()).to_series().to_list()
    assert keys == ["11-5227002-T-C", "X-10-G-A", "M-3-A-G"]


@pytest.mark.parametrize(
    ("effect_allele", "other_allele", "expected"),
    [
        ("C", "T", 0.5),  # reported for alt
        ("T", "C", -0.5),  # reported for ref
        ("G", "A", 0.5),  # strand-flipped, reported for alt
        ("A", "G", -0.5),  # strand-flipped, reported for ref
        ("G", "T", None),  # alleles do not match
    ],
)
def test_orient_effect(effect_allele: str, other_allele: str, expected: float | None) -> None:
    assert orient_effect(0.5, effect_allele, other_allele, ref="T", alt="C") == expected


def test_orient_effect_refuses_palindromic_strand_guessing() -> None:
    assert orient_effect(0.5, "T", "A", ref="A", alt="T") == 0.5  # exact match is fine
    assert orient_effect(0.5, "G", "C", ref="A", alt="T") is None  # no guessing


def test_reference_check(tmp_path: Path) -> None:
    fasta = tmp_path / "ref.fa"
    fasta.write_text(">chr11\nACGTACGTAC\n")
    pysam.faidx(str(fasta))
    reference = FastaReference(fasta)
    variants = pl.DataFrame({"chrom": ["11", "11"], "pos": [1, 2], "ref": ["A", "G"]})
    bad = ref_mismatches(variants, reference)
    assert bad.to_dicts() == [{"chrom": "11", "pos": 2, "ref": "G"}]
