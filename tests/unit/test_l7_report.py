from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl

from regvar.config import load_run_config
from regvar.l7_report import outputs, provenance, report
from regvar.l7_report.ledger import measured_share, top_k_probability
from regvar.l7_report.run import design_summary
from tests import synthetic


def test_top_k_probability_counts_draws_in_the_top() -> None:
    draws = np.array([[0.9, 0.9, 0.1], [0.5, 0.1, 0.9], [0.1, 0.2, 0.2]])
    probs = top_k_probability(draws, (1, 2))
    assert probs[1].tolist() == [2 / 3, 1 / 3, 0.0]
    assert probs[2].tolist() == [2 / 3, 2 / 3, 2 / 3]  # every variant is top-2 in 2 of 3 draws


def test_measured_share_is_the_lab_part_of_the_contributions() -> None:
    ledger = pl.DataFrame(
        {
            "variant_key": ["v", "v", "v"],
            "gene_id": ["G"] * 3,
            "modality": ["mpra", "alphagenome_expression", "conservation"],
            "kind": ["lab", "computed", "computed"],
            "delta_points": [3, -1, 0],
        }
    )
    assert measured_share(ledger)["measured_share"].to_list() == [0.75]


def test_icons_cover_lab_alphagenome_and_conservation() -> None:
    measurements, variants = synthetic.panel(n_per_gene=2)
    keys = variants.select("variant_key", "gene_id")
    availability = keys.with_columns(
        modality=pl.lit("eqtl"), status=pl.lit("absent"), absence_reason=pl.lit("untestable")
    )
    table = provenance.icons(availability, measurements, variants)
    states = dict(
        table.filter(pl.col("variant_key") == "G_LOF1-1").select("modality", "state").rows()
    )
    assert states["eqtl"] == "untestable"
    assert states["alphagenome_expression"] == "computed_calibration_only"  # lab result exists
    assert states["conservation"] == "conservation"
    gap = table.filter(
        (pl.col("variant_key") == "G_LOF1-0") & (pl.col("modality") == "alphagenome_expression")
    )
    assert gap["state"].to_list() == ["computed"]
    line = provenance.icon_strings(table).filter(pl.col("variant_key") == "G_LOF1-1")["provenance"][
        0
    ]
    assert "eqtl ×" in line and "conservation ▲" in line


def test_flags_name_each_warning() -> None:
    _, variants = synthetic.panel(n_per_gene=2)
    variants = variants.with_columns(
        cites_mpra=pl.col("variant_key") == "G_LOF1-0",
        in_scope=pl.col("gene_id") != "G_UNK",
    )
    evidence = pl.DataFrame(
        {
            "variant_key": ["G_GOF-0"],
            "gene_id": ["G_GOF"],
            "species": ["mouse"],
            "status": ["tested_null"],
        }
    )
    calibration = variants.select("variant_key", "gene_id").with_columns(
        strength=pl.lit("indeterminate")
    )
    measurements, _ = synthetic.panel(n_per_gene=2)
    flags = dict(
        provenance.flags(variants, measurements, evidence, calibration)
        .select("variant_key", "flags")
        .rows()
    )
    assert flags["G_LOF1-0"] == "possible_label_circularity"
    assert flags["G_GOF-0"] == "mouse_cell_evidence"
    assert flags["G_UNK-0"] == "outside_mechanism_scope"
    assert flags["G_LOF2-1"] == ""
    blind = variants.with_columns(mechanism_unobservable=pl.col("variant_key") == "G_LOF2-1")
    flags = dict(
        provenance.flags(blind, measurements, evidence, calibration)
        .select("variant_key", "flags")
        .rows()
    )
    assert flags["G_LOF2-1"] == "mechanism_unobservable"
    assert "mechanism_unobservable" in provenance.FLAGS


def test_alphagenome_flags_name_the_actual_reason() -> None:
    """A proxy-context promoter prediction is not flagged as distal, and vice versa."""
    keys = ["near_proxy", "far_exact", "partial_window", "lab_only"]
    variants = pl.DataFrame(
        {
            "variant_key": keys,
            "gene_id": ["G"] * 4,
            "region_class": ["promoter", "distal", "promoter", "distal"],
            "tss_distance": [-80, 120_000, 200, 90_000],
            "in_scope": [True] * 4,
            "is_labelled": [False] * 4,
        }
    ).with_columns(
        cites_mpra=pl.lit(False),
        functional_evidence_text=pl.lit(False),
        computational_evidence_text=pl.lit(False),
    )
    measurements = pl.DataFrame(
        {
            "variant_key": keys,
            "gene_id": ["G"] * 4,
            "kind": ["alphagenome", "alphagenome", "alphagenome", "lab"],
            "scoring_use": [True] * 4,
            "match_proxy": [1.0, 0.0, 0.0, 0.0],
            "coverage_tss": [0.0, 0.0, 0.0, 0.0],
            "coverage_partial": [0.0, 0.0, 1.0, 0.0],
        }
    )
    evidence = pl.DataFrame(
        schema={"variant_key": pl.Utf8, "gene_id": pl.Utf8, "species": pl.Utf8, "status": pl.Utf8}
    )
    calibration = variants.select("variant_key", "gene_id").with_columns(
        strength=pl.lit("indeterminate")
    )
    flags = dict(
        provenance.flags(variants, measurements, evidence, calibration)
        .select("variant_key", "flags")
        .rows()
    )
    assert flags == {
        "near_proxy": "proxy_context_prediction",
        "far_exact": "distal_prediction",
        "partial_window": "partial_gene_window",
        "lab_only": "",  # no AlphaGenome record in the score: nothing to warn about
    }
    assert set(provenance.FLAGS) >= {f for value in flags.values() for f in value.split(",") if f}


def _table() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "variant_key": ["1-100-A-G", "X-5-C-T"],
            "gene_id": ["G1", "G2"],
            "gene_symbol": ["ONE", "TWO"],
            "chrom": ["1", "X"],
            "pos": [100, 5],
            "ref": ["A", "C"],
            "alt": ["G", "T"],
            "region_class": ["promoter", "utr3"],
            "tss_distance": [-10, 500],
            "label": ["pathogenic", None],
            "clinvar_id": ["123", None],
            "in_scope": [True, False],
            "stratum": ["rich", "sparse"],
            "mechanism": ["loss_of_function", "unknown"],
            "phylop": [3.1, float("nan")],
            "activity_mean": [0.1, 0.0],
            "activity_sd": [0.5, 1.0],
            "expression_mean": [-1.2, 0.0],
            "expression_sd": [0.3, 1.0],
            "splicing_mean": [0.1, 0.8],
            "splicing_sd": [0.1, 0.6],
            "p_mean": [0.92, 0.2],
            "p_lo": [0.8, 0.05],
            "p_hi": [0.98, 0.5],
            "fit": ["logo:G1", "full"],
            "posterior": [0.97, None],
            "points": [4, None],
            "strength": ["pathogenic_strong", "out_of_scope"],
            "rank": [None, None],
            "flags": ["", "outside_mechanism_scope"],
            "provenance": ["mpra ● | eqtl ×", "conservation –"],
            "baseline_points": [3, 0],
            "measured_share": [1.0, None],
        }
    )


def test_vcf_has_header_and_info_fields(tmp_path: Path) -> None:
    path = tmp_path / "out.vcf"
    outputs.write_vcf(_table(), path, "test")
    lines = path.read_text(encoding="utf-8").splitlines()
    assert lines[0] == "##fileformat=VCFv4.2"
    body = [line for line in lines if not line.startswith("#")]
    assert body[0].startswith("1\t100\tclinvar:123\tA\tG")
    info = dict(item.split("=", 1) for item in body[0].split("\t")[7].split(";"))
    assert info["RV_PTS"] == "4" and info["RV_STRATUM"] == "rich"
    assert info["RV_PROV"] == "mpra:observed,eqtl:untestable"  # VCF 4.2 text is ASCII
    assert all(line.isascii() for line in lines)
    headers = {line.split(",")[0]: line for line in lines if line.startswith("##INFO")}
    assert (
        "Number=." in headers["##INFO=<ID=RV_PROV"] and "Number=1" in headers["##INFO=<ID=RV_PTS"]
    )
    contigs = [line for line in lines if line.startswith("##contig")]
    assert contigs == ["##contig=<ID=1,assembly=GRCh38>", "##contig=<ID=X,assembly=GRCh38>"]
    assert "RV_POST" not in dict(i.split("=", 1) for i in body[1].split("\t")[7].split(";"))


def test_jsonl_has_one_record_per_variant(tmp_path: Path) -> None:
    import json

    path = tmp_path / "v.jsonl"
    prov = pl.DataFrame(
        {
            "variant_key": ["1-100-A-G"],
            "gene_id": ["G1"],
            "modality": ["mpra"],
            "state": ["observed"],
            "icon": ["●"],
            "detail": [None],
        }
    )
    outputs.write_jsonl(_table(), prov, pl.DataFrame(), path)
    records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    assert len(records) == 2
    assert records[0]["q2_pathogenicity"]["acmg_points"] == 4
    assert records[0]["provenance"][0]["state"] == "observed"
    assert records[1]["conservation_phylop"] is None
    assert records[1]["flags"] == ["outside_mechanism_scope"]


def test_report_and_model_card_render(tmp_path: Path) -> None:
    common = {"run_id": "t", "created": "now", "code_sha": "abc123def456"}
    table = _table().with_columns(rank=pl.Series([1, None]), p_top10=pl.Series([0.9, None]))
    report.render_report(
        tmp_path / "index.html",
        common
        | {
            "counts": [{"group": "rich", "variants": 1, "pathogenic": 1, "benign": 0, "vus": 0}],
            "strata": [
                {
                    "stratum": "rich",
                    "evaluable": True,
                    "prior": 0.1,
                    "prior_ci95": [0.05, 0.2],
                    "n_bootstraps": 10,
                    "counts": {"pathogenic": 30, "benign": 40, "population": 100},
                    "score_ranges": [{"points": 4, "from": 1.0, "to": 3.0}],
                },
                {
                    "stratum": "sparse",
                    "evaluable": False,
                    "note": "few labels",
                    "counts": {"pathogenic": 3, "benign": 4, "population": 0},
                },
            ],
            "metrics": [],
            "notes": [],
            "masking": {"auroc_masked": 0.7},
            "top": table.filter(pl.col("rank").is_not_null()).to_dicts(),
            "topk": [10],
            "cases": [{"title": "Case", "v": table.row(0, named=True), "ledger": []}],
        },
    )
    html = (tmp_path / "index.html").read_text(encoding="utf-8")
    assert "Research use only" in html and "1-100-A-G" in html and "not evaluable" in html
    report.render_model_card(
        tmp_path / "card.html",
        common | {"sources": [("x", "1")], "data_summary": "d", "metrics": []},
    )
    card = (tmp_path / "card.html").read_text(encoding="utf-8")
    assert "Not for clinical decision-making" in card and "only where those are missing" in card
    assert "Design of this run" not in card
    report.render_model_card(
        tmp_path / "card_off.html",
        common
        | {
            "sources": [],
            "data_summary": "d",
            "metrics": [],
            "alphagenome_use": "alongside them,",
            "design": [{"name": "AlphaGenome use", "text": "Gap rule off"}],
        },
    )
    card = (tmp_path / "card_off.html").read_text(encoding="utf-8")
    assert "alongside them" in card and "Design of this run" in card and "Gap rule off" in card


def test_model_card_names_the_design_of_each_run(repo: Path) -> None:
    def summary(name: str) -> dict[str, str]:
        config = load_run_config(repo / f"configs/{name}.yaml")
        return {row["name"]: row["text"] for row in design_summary(config)}

    v1 = summary("run_v1")
    assert v1["AlphaGenome use"].startswith("Gap rule strict")
    assert "noisy measurements" in v1["Coded lab results"]
    assert "full-data fit" in v1["Calibration"] and "never fall" not in v1["Calibration"]
    assert not any(name.startswith("Unobservable") for name in v1)
    calibrated = summary("run_v1_1_calibrated")
    assert calibrated["Shared data"].endswith("run v1.")
    assert calibrated["Coded lab results"].startswith("splicing_assay")
    assert "no benign points" in calibrated["Unobservable: SHH mpra"]
    assert "bootstrap fits" in calibrated["Calibration"]
    assert "never fall" in calibrated["Calibration"]
    assert summary("run_v1_1_off")["AlphaGenome use"].startswith("Gap rule off")


def test_ranks_keep_keys_and_order_vus_by_posterior() -> None:
    from regvar.l7_report.run import ranks

    variants = pl.DataFrame(
        {
            "variant_key": ["v1", "v2", "v3", "v4"],
            "gene_id": ["G"] * 4,
            "is_vus": [True, True, True, False],
            "in_scope": [True, True, False, True],
        }
    )
    scores = pl.DataFrame(
        {
            "variant_key": ["v1", "v2", "v3", "v4"],
            "gene_id": ["G"] * 4,
            "p_mean": [0.2, 0.9, 0.99, 0.5],
        }
    )
    keys = scores.select("variant_key", "gene_id")
    draws = np.array([[0.2, 0.1], [0.9, 0.8], [0.99, 0.99], [0.5, 0.5]], dtype=np.float32)
    table = ranks(variants, scores, keys, draws, (1,))
    assert table.columns == ["variant_key", "gene_id", "rank", "p_top1"]
    assert table["variant_key"].to_list() == ["v2", "v1"]  # in-scope VUS only, best first
    assert table["rank"].to_list() == [1, 2]
    assert table["p_top1"].to_list() == [1.0, 0.0]
