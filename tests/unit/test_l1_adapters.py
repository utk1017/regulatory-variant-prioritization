from __future__ import annotations

import json

import numpy as np
import polars as pl
import pytest
from scipy.stats import false_discovery_control

from regvar.l1_evidence import adapters
from regvar.l1_evidence.common import with_bh_qvalues
from regvar.rules import validate_evidence

VARIANTS = pl.DataFrame(
    {
        "variant_key": ["11-100-A-G", "11-101-C-T", "11-102-G-A"],
        "gene_id": ["G", "G", "G"],
        "chrom": ["11", "11", "11"],
        "pos": [100, 101, 102],
    }
)


def by_key(evidence: pl.DataFrame) -> dict[str, dict[str, object]]:
    return {row["variant_key"]: row for row in evidence.iter_rows(named=True)}


def test_bh_qvalues_match_scipy_within_groups() -> None:
    rng = np.random.default_rng(1)
    p = rng.uniform(size=40) ** 3
    frame = pl.DataFrame({"group": ["a"] * 20 + ["b"] * 20, "pvalue": p})
    q = with_bh_qvalues(frame, group="group")["qvalue"].to_numpy()
    expected = np.concatenate([false_discovery_control(p[:20]), false_discovery_control(p[20:])])
    np.testing.assert_allclose(q, expected)


def test_population_records_frequency_and_absence() -> None:
    gnomad = pl.DataFrame(
        {"variant_key": ["11-100-A-G"], "af": [0.02], "an": [150000], "ac": [3000]}
    )
    evidence = validate_evidence(adapters.population(VARIANTS, gnomad, "v4.1"))
    rows = by_key(evidence)
    assert (rows["11-100-A-G"]["status"], rows["11-100-A-G"]["effect"]) == (
        "observed_positive",
        0.02,
    )
    assert json.loads(rows["11-100-A-G"]["extra"]) == {"ac": 3000}
    assert (rows["11-101-C-T"]["status"], rows["11-101-C-T"]["absence_reason"]) == (
        "absent",
        "not_covered",
    )
    assert set(evidence["source_type"]) == {"population"}


def test_kircher_records_use_fdr_and_context_map() -> None:
    effects = pl.DataFrame(
        {
            "variant_key": ["11-100-A-G", "11-101-C-T", "11-100-A-G"],
            "element": ["HBB", "HBB", "HBB"],
            "condition": ["HBB", "HBB", "HBB_rep2"],
            "effect": [-1.5, 0.05, -1.2],
            "se": [0.1, 0.2, 0.15],
            "pvalue": [1e-12, 0.8, 1e-9],
            "barcodes": [100, 90, 80],
            "dna_count": [1000, 900, 800],
            "rna_count": [200, 950, 300],
        }
    )
    panel = pl.DataFrame({"gene_id": ["G"], "kircher_element": ["HBB"]})
    context_map = pl.DataFrame(
        {
            "source": ["kircher_mpra", "kircher_mpra"],
            "source_context": ["HBB", "HBB_rep2"],
            "context_curie": ["local:HEL", "local:HEL"],
            "context_label": ["HEL 92.1.7", "HEL 92.1.7"],
            "species": ["human", "human"],
        }
    )
    evidence = validate_evidence(
        adapters.kircher_mpra(VARIANTS, effects, panel, context_map, fdr=0.05, version="2019")
    )
    assert evidence.height == 4  # two conditions for 100, one for 101, absent for 102
    measured = evidence.filter(pl.col("status") != "absent").sort("channel", "variant_key")
    assert measured.select("variant_key", "status", "channel").rows() == [
        ("11-100-A-G", "observed_positive", "kircher_mpra:HBB"),
        ("11-101-C-T", "tested_null", "kircher_mpra:HBB"),
        ("11-100-A-G", "observed_positive", "kircher_mpra:HBB_rep2"),
    ]
    assert evidence.filter(pl.col("variant_key") == "11-102-G-A")["status"].to_list() == ["absent"]


def test_kircher_requires_every_condition_in_the_context_map() -> None:
    effects = pl.DataFrame(
        {
            "variant_key": ["11-100-A-G"],
            "element": ["HBB"],
            "condition": ["NEW"],
            "effect": [0.1],
            "se": [0.1],
            "pvalue": [0.5],
            "barcodes": [5],
            "dna_count": [5],
            "rna_count": [5],
        }
    )
    panel = pl.DataFrame({"gene_id": ["G"], "kircher_element": ["HBB"]})
    context_map = pl.DataFrame(
        {
            "source": [],
            "source_context": [],
            "context_curie": [],
            "context_label": [],
            "species": [],
        },
        schema=dict.fromkeys(
            ["source", "source_context", "context_curie", "context_label", "species"], pl.Utf8
        ),
    )
    with pytest.raises(ValueError, match="context_map"):
        adapters.kircher_mpra(VARIANTS, effects, panel, context_map, fdr=0.05, version="2019")


def test_conservation_records_score_and_skip_nan() -> None:
    phylop = pl.DataFrame({"chrom": ["11", "11"], "pos": [100, 101], "phylop": [5.2, float("nan")]})
    evidence = validate_evidence(adapters.conservation(VARIANTS, phylop, "241way"))
    rows = by_key(evidence)
    assert rows["11-100-A-G"]["effect"] == 5.2
    assert rows["11-101-C-T"]["status"] == "absent"
    assert set(evidence["source_type"]) == {"computational"}


CONTEXTS = pl.DataFrame(
    {
        "source": ["griesemer_mpra"],
        "source_context": ["HEPG2"],
        "context_curie": ["EFO:0001187"],
        "context_label": ["HepG2"],
        "species": ["human"],
    }
)


def test_utr_mpra_records() -> None:
    effects = pl.DataFrame(
        {"variant_key": ["11-100-A-G", "11-101-C-T"], "cell_line": ["HEPG2", "HEPG2"],
         "effect": [0.8, 0.01], "se": [0.1, 0.1], "pvalue": [1e-9, 0.9], "qvalue": [1e-7, 0.95]}
    )  # fmt: skip
    evidence = validate_evidence(
        adapters.utr_mpra(VARIANTS, effects, CONTEXTS, fdr=0.05, version="447dd06")
    )
    rows = by_key(evidence)
    assert rows["11-100-A-G"]["status"] == "observed_positive"
    assert rows["11-101-C-T"]["status"] == "tested_null"
    assert rows["11-102-G-A"]["status"] == "absent"


def test_qtl_marks_rare_variants_untestable() -> None:
    frequency = pl.DataFrame({"variant_key": ["11-100-A-G", "11-101-C-T"], "af": [0.2, 0.0001]})
    records = pl.DataFrame(
        {"variant_key": ["11-100-A-G"], "gene_id": ["G"], "dataset_id": ["QTD1"],
         "quant_method": ["ge"], "tissue_curie": ["UBERON:0001114"], "tissue_label": ["liver"],
         "sample_size": [200], "beta": [0.4], "se": [0.05], "pvalue": [1e-12],
         "molecular_trait_id": ["G"], "maf": [0.2], "an": [400]}
    )  # fmt: skip
    evidence = validate_evidence(
        adapters.qtl(VARIANTS, frequency, records, records, min_af=0.01, pvalue=1e-5, version="r8")
    )
    eqtl = by_key(evidence.filter(pl.col("modality") == "eqtl"))
    assert eqtl["11-100-A-G"]["status"] == "observed_positive"
    assert eqtl["11-101-C-T"]["absence_reason"] == "untestable"  # rare
    assert eqtl["11-102-G-A"]["absence_reason"] == "untestable"  # not in gnomAD: treated as rare
    sqtl = by_key(evidence.filter(pl.col("modality") == "sqtl"))
    assert sqtl["11-100-A-G"]["absence_reason"] == "not_covered"  # common, but no splicing data


def test_not_provided_marks_everything_absent_with_a_note() -> None:
    evidence = validate_evidence(
        adapters.not_provided(VARIANTS, "splicing_assay", "splicevardb", "awaiting download")
    )
    assert set(evidence["status"]) == {"absent"}
    assert json.loads(evidence["extra"][0]) == {"note": "awaiting download"}


def test_crispr_records_are_element_level_and_gene_matched() -> None:
    screens = pl.DataFrame(
        {"element_id": ["E1", "E2"], "chrom": ["11", "11"], "start": [90, 90], "end": [100, 110],
         "gene_id": ["G", "OTHER"], "effect": [-0.4, -0.9], "significant": [True, True],
         "padj": [0.001, 0.001], "power": [0.9, 0.9], "cell_type": ["K562", "K562"],
         "reference": ["x", "x"]}
    )  # fmt: skip
    contexts = pl.DataFrame(
        {"source": ["crispr_benchmark"], "source_context": ["K562"],
         "context_curie": ["EFO:0002067"], "context_label": ["K562"], "species": ["human"]}
    )  # fmt: skip
    evidence = validate_evidence(adapters.crispr(VARIANTS, screens, contexts, version="5058742"))
    rows = by_key(evidence)
    hit = rows["11-100-A-G"]
    assert (hit["status"], hit["element_id"], hit["resolution"]) == (
        "observed_positive",
        "E1",
        "element",
    )
    assert rows["11-101-C-T"]["status"] == "absent"  # outside E1; E2 measures another gene


def test_population_treats_sites_without_called_genotypes_as_not_observed() -> None:
    gnomad = pl.DataFrame(
        {"variant_key": ["11-100-A-G"], "af": [None], "an": [0], "ac": [0]},
        schema={"variant_key": pl.Utf8, "af": pl.Float64, "an": pl.Int64, "ac": pl.Int64},
    )
    evidence = validate_evidence(adapters.population(VARIANTS, gnomad, "v4.1"))
    assert by_key(evidence)["11-100-A-G"]["status"] == "absent"
