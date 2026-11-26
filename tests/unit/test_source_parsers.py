from __future__ import annotations

import gzip
from pathlib import Path

import polars as pl
import pytest

from regvar.sources import clingen, clinvar, g2p, kircher, screen


def _write(path: Path, text: str, *, gz: bool = False) -> Path:
    if gz:
        with gzip.open(path, "wt", encoding="utf-8") as handle:
            handle.write(text)
    else:
        path.write_text(text, encoding="utf-8")
    return path


KIRCHER = """\
Chrom\tPos\tRef\tAlt\tBarcodes\tDNA\tRNA\tCoefficient\tpValue\tElement\tRelease
11\t5227100\tT\tC\t100\t900\t400\t-1.2\t1e-10\tHBB\tGRCh38
11\t5227100\tT\t-\t10\t90\t40\t-0.1\t0.5\tHBB\tGRCh38
11\t5248330\tT\tC\t100\t900\t400\t-1.2\t1e-10\tHBB\tGRCh37
22\t19723300\tG\tA\t50\t500\t500\t0.0\t1.0\tGP1BA\tGRCh38
"""


def test_kircher_keeps_grch38_snvs_and_recovers_se(tmp_path: Path) -> None:
    table = kircher.parse(_write(tmp_path / "k.tsv.gz", KIRCHER, gz=True))
    assert table["variant_key"].to_list() == ["11-5227100-T-C", "22-19723300-G-A"]
    hbb = table.row(0, named=True)
    assert hbb["element"] == "HBB"
    assert hbb["se"] == pytest.approx(1.2 / 6.466, rel=1e-3)  # z for p = 1e-10
    gp1bb = table.row(1, named=True)
    assert gp1bb["element"] == "GP1BB"  # release label GP1BA, chr22 coordinates
    assert gp1bb["se"] is None  # zero effect, p = 1: SE unknown


def test_kircher_rejects_unknown_conditions(tmp_path: Path) -> None:
    text = KIRCHER.replace("GP1BA", "NEWELEMENT")
    with pytest.raises(ValueError, match="Unmapped"):
        kircher.parse(_write(tmp_path / "k.tsv.gz", text, gz=True))


VCF = """\
##fileformat=VCFv4.1
#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO
11\t5227002\t15333\tT\tC\t.\t.\tALLELEID=30172;CLNSIG=Pathogenic;CLNREVSTAT=reviewed_by_expert_panel;GENEINFO=HBB:3043;MC=SO:0001623|5_prime_UTR_variant;ORIGIN=1
11\t5227003\t2\tT\tC\t.\t.\tALLELEID=2;CLNSIG=Benign/Likely_benign;CLNREVSTAT=criteria_provided,_single_submitter;GENEINFO=HBB:3043|LOC1:1;ORIGIN=1
11\t5227004\t3\tT\tC\t.\t.\tALLELEID=3;CLNSIG=Pathogenic|risk_factor;CLNREVSTAT=criteria_provided,_single_submitter;ORIGIN=1
11\t5227005\t4\tT\tC\t.\t.\tALLELEID=4;CLNSIG=Pathogenic,_low_penetrance;CLNREVSTAT=no_assertion_criteria_provided;ORIGIN=1
11\t5227006\t5\tT\tC\t.\t.\tALLELEID=5;CLNSIG=Uncertain_significance;CLNREVSTAT=criteria_provided,_single_submitter;ORIGIN=2
11\t5227007\t6\tTA\tT\t.\t.\tALLELEID=6;CLNSIG=Pathogenic;CLNREVSTAT=reviewed_by_expert_panel
MT\t3243\t7\tA\tG\t.\t.\tALLELEID=7;CLNSIG=Likely_pathogenic;CLNREVSTAT=criteria_provided,_multiple_submitters,_no_conflicts
"""


def test_clinvar_labels_are_conservative(tmp_path: Path) -> None:
    table = clinvar.parse(_write(tmp_path / "c.vcf.gz", VCF, gz=True))
    labels = dict(zip(table["clinvar_id"], table["label"], strict=True))
    assert labels == {
        "15333": "pathogenic",
        "2": "benign",
        "3": None,  # mixes a risk-factor term
        "4": None,  # low penetrance
        "5": "vus",
        "7": "pathogenic",
    }  # the indel (ID 6) is dropped entirely


def test_clinvar_fields(tmp_path: Path) -> None:
    table = clinvar.parse(_write(tmp_path / "c.vcf.gz", VCF, gz=True))
    by_id = {row["clinvar_id"]: row for row in table.iter_rows(named=True)}
    hbb = by_id["15333"]
    assert hbb["variant_key"] == "11-5227002-T-C"
    assert hbb["review_stars"] == 3
    assert hbb["gene_symbols"] == ["HBB"]
    assert hbb["consequences"] == ["5_prime_UTR_variant"]
    assert by_id["2"]["gene_symbols"] == ["HBB", "LOC1"]
    assert by_id["5"]["somatic_only"] is True
    assert by_id["4"]["review_stars"] == 0
    assert by_id["7"]["variant_key"] == "M-3243-A-G"
    assert by_id["7"]["chrom"] == "M"


def test_clinvar_strict_mode_drops_likely(tmp_path: Path) -> None:
    table = clinvar.parse(_write(tmp_path / "c.vcf.gz", VCF, gz=True), include_likely=False)
    labels = dict(zip(table["clinvar_id"], table["label"], strict=True))
    assert labels["2"] is None and labels["7"] is None and labels["15333"] == "pathogenic"


VALIDITY = """\
"CLINGEN GENE DISEASE VALIDITY CURATIONS","","","","","",""
"FILE CREATED: 2026-11-18","","","","","",""
"WEBPAGE: x","","","","","",""
"+++","+++","+++","+++","+++","+++","+++"
"GENE SYMBOL","GENE ID (HGNC)","DISEASE LABEL","DISEASE ID (MONDO)","MOI","SOP","CLASSIFICATION"
"+++","+++","+++","+++","+++","+++","+++"
"HBB","HGNC:4827","beta-thalassemia","MONDO:0019402","AR","SOP10","Definitive"
"""


def test_clingen_validity(tmp_path: Path) -> None:
    table = clingen.parse_validity(_write(tmp_path / "v.csv", VALIDITY))
    assert table.to_dicts() == [
        {
            "gene_symbol": "HBB",
            "hgnc_id": "HGNC:4827",
            "disease_label": "beta-thalassemia",
            "disease_id": "MONDO:0019402",
            "moi": "AR",
            "classification": "Definitive",
        }
    ]


DOSAGE = """\
#ClinGen Gene Curation Results
#18 Nov,2026
#Gene Symbol\tGene ID\tcytoBand\tGenomic Location\tHaploinsufficiency Score\tTriplosensitivity Score
HBB\t3043\t11p15.4\tchr11:1-2\t30\t0
NEWGENE\t1\t1p1\tchr1:1-2\tNot yet evaluated\tNot yet evaluated
"""


def test_clingen_dosage(tmp_path: Path) -> None:
    table = clingen.parse_dosage(_write(tmp_path / "d.tsv", DOSAGE))
    assert table.select("gene_symbol", "hi_score", "ts_score").rows() == [
        ("HBB", 30, 0),
        ("NEWGENE", None, None),
    ]


def test_g2p_normalises_hgnc_ids(tmp_path: Path) -> None:
    record = dict.fromkeys(g2p.COLUMNS, "")
    record |= {"gene symbol": "HBB", "hgnc id": "4827", "molecular mechanism": "loss of function"}
    lines = [",".join(f'"{c}"' for c in record), ",".join(f'"{v}"' for v in record.values())]
    table = g2p.parse(_write(tmp_path / "g.csv", "\n".join(lines) + "\n"))
    assert table.select("gene_symbol", "hgnc_id", "molecular_mechanism").rows() == [
        ("HBB", "HGNC:4827", "loss of function")
    ]


def test_screen_parse_and_overlap(tmp_path: Path) -> None:
    bed = "chr11\t99\t200\tEH38D1\tEH38E1\tPLS\nchr11\t300\t400\tEH38D2\tEH38E2\tdELS\n"
    bed += "chrUn_KI270302v1\t1\t50\tEH38D3\tEH38E3\tCA\n"
    ccres = screen.parse(_write(tmp_path / "c.bed", bed))
    assert ccres.select("ccre_id", "chrom", "start", "end").rows() == [
        ("EH38E1", "11", 100, 200),
        ("EH38E2", "11", 301, 400),
    ]
    positions = pl.DataFrame({"chrom": ["11"] * 4, "pos": [99, 100, 250, 400]})
    hits = screen.overlaps(positions, ccres).sort("pos")
    assert hits.select("pos", "ccre_class").rows() == [(100, "PLS"), (400, "dELS")]


def test_clinvar_prefilters_run_inside_duckdb(tmp_path: Path) -> None:
    vcf = VCF + (
        "11\t5227010\t8\tT\tC\t.\t.\tALLELEID=8;CLNSIG=Pathogenic;"
        "CLNREVSTAT=criteria_provided,_single_submitter;MC=SO:0001583|missense_variant;ORIGIN=1\n"
        "11\t5227011\t9\tT\tC\t.\t.\tALLELEID=9;CLNSIG=Conflicting_classifications_of_pathogenicity;"
        "CLNREVSTAT=criteria_provided,_conflicting_classifications;ORIGIN=1\n"
    )
    path = _write(tmp_path / "c.vcf.gz", vcf, gz=True)
    kept = clinvar.parse(path, classified_only=True, min_review_stars=1, noncoding_only=True)
    # 8: coding-only consequence; 9: conflicting; 4: zero stars; 6: indel
    assert sorted(kept["clinvar_id"].to_list()) == ["15333", "2", "3", "5", "7"]
    assert clinvar.parse(path).height == 8
