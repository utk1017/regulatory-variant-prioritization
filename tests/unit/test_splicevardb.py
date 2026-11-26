from __future__ import annotations

import json
import re

import polars as pl

from regvar.config import CircularityConfig
from regvar.l1_evidence.adapters import SPLICING_SE, splicing_assay
from regvar.rules import validate_evidence
from regvar.sources.splicevardb import parse_entries

ENTRIES = [
    ("chr17", 31158989, 31158990, "NM_001042492.3:c.205-19T>A\t3\t.\t0\t0\t219,61,61\t5"),
    ("chr17", 31158985, 31158986, "NM_001042492.3:c.205-23G>A\t1\t.\t0\t0\t57,135,204\t5"),
    ("chr1", 99, 100, "rs12345\t3\t.\t0\t0\t219,61,61\t5"),  # no alleles: dropped
    ("chr2", 499, 500, "NM_000001.1:c.100+200G>T\t2\t.\t0\t0\t128,82,160\t5"),  # minus-strand gene
    ("chr2", 599, 600, "NM_000001.1:c.50-300C>A\t0\t.\t0\t0\t0,0,0\t5"),  # conflicting
    ("chr2", 499, 500, "NM_000002.1:c.10+5G>T\t3\t.\t0\t0\t219,61,61\t5"),  # 2nd transcript
]


def test_entries_become_positions_alleles_and_classes() -> None:
    calls = parse_entries(ENTRIES)
    assert calls.height == 5
    first = calls.row(0, named=True)
    assert (first["chrom"], first["pos"], first["tx_ref"], first["tx_alt"]) == (
        "17",
        31158990,
        "T",
        "A",
    )
    assert first["classification"] == "splice_altering"
    assert set(calls["classification"]) == {
        "splice_altering",
        "normal",
        "low_frequency",
        "conflicting",
    }


def test_adapter_matches_alleles_on_the_gene_strand() -> None:
    variants = pl.DataFrame(
        {
            "variant_key": [
                "17-31158990-T-A",
                "17-31158986-G-C",
                "2-500-C-A",
                "2-600-G-T",
                "3-1-A-G",
            ],
            "gene_id": ["NF1", "NF1", "MINUS", "MINUS", "OTHER"],
            "chrom": ["17", "17", "2", "2", "3"],
            "pos": [31158990, 31158986, 500, 600, 1],
            "ref": ["T", "G", "C", "G", "A"],
            "alt": ["A", "C", "A", "T", "G"],
        }
    )
    transcripts = pl.DataFrame({"gene_id": ["NF1", "MINUS", "OTHER"], "strand": ["+", "-", "+"]})
    records = validate_evidence(
        splicing_assay(variants, parse_entries(ENTRIES), transcripts, version="2024-11")
    )
    by = {r["variant_key"]: r for r in records.iter_rows(named=True)}
    assert by["17-31158990-T-A"]["status"] == "observed_positive"
    assert by["17-31158990-T-A"]["effect"] == 1.0 and by["17-31158990-T-A"]["se"] == SPLICING_SE
    assert by["17-31158986-G-C"]["status"] == "absent"  # SpliceVarDB tested G>A, not G>C
    # minus strand: transcript G>T is genomic C>A; of two transcripts the strongest call wins
    minus = by["2-500-C-A"]
    assert minus["status"] == "observed_positive" and minus["effect"] == 1.0
    assert json.loads(minus["extra"])["n_entries"] == 2
    assert by["2-600-G-T"]["status"] == "absent"  # conflicting: not used
    assert by["3-1-A-G"]["absence_reason"] == "not_covered"


def test_normal_splicing_is_a_tested_null() -> None:
    entries = [("chr5", 9, 10, "NM_9.1:c.1-40A>G\t1\t.\t0\t0\t0,0,255\t5")]
    variants = pl.DataFrame(
        {
            "variant_key": ["5-10-A-G"],
            "gene_id": ["G"],
            "chrom": ["5"],
            "pos": [10],
            "ref": ["A"],
            "alt": ["G"],
        }
    )
    records = splicing_assay(
        variants,
        parse_entries(entries),
        pl.DataFrame({"gene_id": ["G"], "strand": ["+"]}),
        version="x",
    )
    row = validate_evidence(records).row(0, named=True)
    assert (row["status"], row["effect"]) == ("tested_null", 0.0)


def test_splicing_assay_words_count_as_functional_evidence() -> None:
    pattern = re.compile(CircularityConfig().functional_terms)
    for text in (
        "Minigene assay showed exon skipping",
        "RT-PCR of patient RNA",
        "RNA analysis revealed aberrant splicing",
        "PS3 applied",
    ):
        assert pattern.search(text), text
    assert not pattern.search("segregates with disease in three families")


def test_criteria_menu_sentences_do_not_count_as_an_assay() -> None:
    from regvar.l0_intake.circularity import circularity_flags

    menu = (
        "This alteration is classified as benign based on a combination of the following: seen "
        "in unaffected individuals, population frequency, RNA analysis, in silico models."
    )
    submissions = pl.DataFrame(
        {
            "clinvar_id": ["menu", "assay"],
            "text": [menu, menu + " RNA studies have demonstrated abnormal splicing."],
        }
    )
    flags = circularity_flags(
        pl.Series(["menu", "assay"]),
        pl.DataFrame(
            {"clinvar_id": [], "pmid": []}, schema={"clinvar_id": pl.Utf8, "pmid": pl.Utf8}
        ),
        submissions,
        CircularityConfig(),
    ).sort("clinvar_id")
    assert flags["functional_evidence_text"].to_list() == [True, False]  # assay, menu
