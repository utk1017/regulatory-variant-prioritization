from __future__ import annotations

from pathlib import Path

import polars as pl
import pytest

from regvar.config import RegionsConfig
from regvar.l0_intake.panel import (
    PANEL_COLUMNS,
    candidate_genes,
    extra_regions,
    load_disease_tissue,
    load_panel,
)
from tests.unit.test_regions import FEATURES, TRANSCRIPTS

ROW = {
    "gene_symbol": "SHH",
    "gene_id": "ENSG00000164690",
    "disease_id": "MONDO:0008016",
    "disease_label": "preaxial polydactyly",
    "mechanism": "gain_of_function",
    "inheritance": "AD",
    "kircher_element": "ZRS",
    "extra_regions": "7:156791119-156791603;chr7:100-200",
    "selection": "kircher",
    "scope": "in_scope",
    "notes": "ZRS ectopic anterior SHH expression",
}


def _panel_file(tmp_path: Path, *rows: dict[str, str]) -> Path:
    lines = ["\t".join(PANEL_COLUMNS)] + ["\t".join(r[c] for c in PANEL_COLUMNS) for r in rows]
    path = tmp_path / "panel.tsv"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def test_panel_loads_and_parses_extra_regions(tmp_path: Path) -> None:
    panel = load_panel(_panel_file(tmp_path, ROW))
    regions = extra_regions(panel).sort("start")
    assert regions.rows() == [
        ("ENSG00000164690", "7", 100, 200),
        ("ENSG00000164690", "7", 156791119, 156791603),
    ]


@pytest.mark.parametrize(
    ("field", "value"),
    [("mechanism", "toxic"), ("inheritance", "maybe"), ("selection", "x"), ("scope", "all")],
)
def test_panel_rejects_invalid_vocabulary(tmp_path: Path, field: str, value: str) -> None:
    with pytest.raises(ValueError, match=field):
        load_panel(_panel_file(tmp_path, ROW | {field: value}))


def test_panel_rejects_duplicate_pairs(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="duplicate"):
        load_panel(_panel_file(tmp_path, ROW, ROW))


def test_empty_panel_is_valid(tmp_path: Path) -> None:
    assert load_panel(_panel_file(tmp_path)).height == 0


def test_candidates_count_regulatory_labels_only() -> None:
    clinvar = pl.DataFrame(
        {
            "variant_key": [
                "11-2100-A-G",
                "11-1975-A-G",
                "11-1900-A-G",
                "11-1550-A-G",
                "11-1551-A-G",
                "11-1552-A-G",
            ],
            "chrom": ["11"] * 6,
            "pos": [2100, 1975, 1900, 1550, 1551, 1552],
            "label": ["pathogenic", "pathogenic", "pathogenic", "benign", "vus", "pathogenic"],
            "review_stars": [2, 1, 3, 1, 1, 0],
            "somatic_only": [False] * 6,
            "gene_symbols": [["GENE"]] * 6,
        }
    )
    validity = pl.DataFrame(
        {
            "gene_symbol": ["GENE", "GENE"],
            "moi": ["AR", "AR"],
            "classification": ["Limited", "Definitive"],
        }
    )
    g2p = pl.DataFrame(
        {
            "gene_symbol": ["GENE"],
            "molecular_mechanism": ["loss of function"],
            "allelic_requirement": ["biallelic_autosomal"],
        }
    )
    kircher_regions = pl.DataFrame(
        {"element": ["E1"], "chrom": ["11"], "start": [1990], "end": [2050], "n_snvs": [10]}
    )
    config = RegionsConfig(promoter_bp=500, splice_window_bp=20, intron_proximal_bp=100)
    row = candidate_genes(
        clinvar, TRANSCRIPTS, FEATURES, validity, g2p, kircher_regions, config
    ).row(0, named=True)
    # promoter + utr5 pathogenic; coding excluded; zero-star excluded
    assert (row["n_pathogenic"], row["n_benign"], row["n_vus"]) == (2, 1, 1)
    assert (row["p_promoter"], row["p_utr5"], row["p_intron_deep"]) == (1, 1, 0)
    assert row["clingen_best"] == "Definitive"
    assert row["kircher_element"] == "E1"


def _tissue_file(tmp_path: Path, rows: list[str]) -> Path:
    path = tmp_path / "disease_tissue.tsv"
    header = "disease_id\tcontext_curie\tcontext_label\trelevance\trationale"
    path.write_text("\n".join([header, *rows]) + "\n", encoding="utf-8")
    return path


def test_disease_tissue_requires_a_primary_context_per_panel_disease(tmp_path: Path) -> None:
    panel = load_panel(_panel_file(tmp_path, ROW))
    ok = _tissue_file(tmp_path, ["MONDO:0008016\tUBERON:0004347\tlimb bud\tprimary\tZRS"])
    assert load_disease_tissue(ok, panel).height == 1
    secondary_only = _tissue_file(
        tmp_path, ["MONDO:0008016\tUBERON:0004347\tlimb bud\tsecondary\tx"]
    )
    with pytest.raises(ValueError, match="without a primary"):
        load_disease_tissue(secondary_only, panel)


def test_disease_tissue_rejects_malformed_curies(tmp_path: Path) -> None:
    panel = load_panel(_panel_file(tmp_path, ROW))
    bad = _tissue_file(tmp_path, ["MONDO:0008016\tlimb_bud\tlimb bud\tprimary\tx"])
    with pytest.raises(ValueError, match="CURIE"):
        load_disease_tissue(bad, panel)


def test_curated_tables_in_repo_are_valid(repo: Path) -> None:
    panel = load_panel(repo / "configs/curated/panel.tsv")
    tissues = load_disease_tissue(repo / "configs/curated/disease_tissue.tsv", panel)
    assert panel.height == 35
    assert set(tissues["disease_id"]) == set(panel["disease_id"])
