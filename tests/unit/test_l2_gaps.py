from __future__ import annotations

import polars as pl

from regvar.l2_gaps.gaps import alphagenome_requests, availability, strata
from regvar.l2_gaps.relevance import annotate
from regvar.ontology import Ontology
from regvar.schema import evidence_frame
from tests.helpers import record

ONTOLOGY = Ontology(
    [
        {
            "UBERON:0002107": set(),  # liver
            "UBERON:0001114": {"UBERON:0002107"},  # right lobe of liver (GTEx)
            "CL:0000182": set(),  # hepatocyte
            "UBERON:0000955": set(),  # brain
        }
    ]
)
GENE_CONTEXTS = pl.DataFrame(
    {
        "gene_id": ["G", "G"],
        "context_curie": ["UBERON:0002107", "CL:0000182"],
        "relevance": ["primary", "primary"],
    }
)
CONTEXT_MAP = pl.DataFrame(
    {
        "context_curie": ["EFO:0001187", "EFO:0001185"],
        "human_proxy_curie": ["CL:0000182", ""],  # HepG2 -> hepatocyte; HeLa -> nothing
    }
)


def _absent(variant: str, modality: str, reason: str = "not_covered") -> dict[str, object]:
    return record(
        variant_key=variant,
        gene_id="G",
        modality=modality,
        status="absent",
        absence_reason=reason,
        effect=None,
        se=None,
        pvalue=None,
        context_curie=None,
    )


def _annotated(rows: list[dict[str, object]]) -> pl.DataFrame:
    return annotate(evidence_frame(rows), GENE_CONTEXTS, CONTEXT_MAP, ONTOLOGY)


def test_relevance_via_cell_line_proxy_and_tissue_ontology() -> None:
    rows = [
        record(variant_key="v1", gene_id="G", context_curie="EFO:0001187"),  # HepG2
        record(variant_key="v2", gene_id="G", context_curie="EFO:0001185"),  # HeLa
        record(variant_key="v3", gene_id="G", modality="eqtl", context_curie="UBERON:0001114"),
        record(variant_key="v4", gene_id="G", modality="eqtl", context_curie="UBERON:0000955"),
        record(
            variant_key="v5",
            gene_id="G",
            modality="conservation",
            source_type="computational",
            context_curie=None,
            se=None,
            pvalue=None,
        ),
    ]
    relevance = dict(_annotated(rows).select("variant_key", "relevance").rows())
    assert relevance == {
        "v1": "primary", "v2": "none", "v3": "primary", "v4": "none", "v5": "not_applicable",
    }  # fmt: skip


def test_results_only_in_irrelevant_contexts_count_as_wrong_context() -> None:
    rows = [record(variant_key="v1", gene_id="G", context_curie="EFO:0001185")]  # HeLa only
    status = availability(_annotated(rows)).row(0, named=True)
    assert (status["status"], status["absence_reason"]) == ("absent", "wrong_context")


def test_strata_need_a_relevant_allele_level_lab_result() -> None:
    rows = [
        record(variant_key="v1", gene_id="G", context_curie="EFO:0001187"),  # MPRA, relevant
        record(variant_key="v2", gene_id="G", context_curie="EFO:0001185"),  # MPRA, irrelevant
        _absent("v3", "mpra"),
        record(
            variant_key="v3",
            gene_id="G",
            modality="crispr",
            resolution="element",
            element_id="E1",
            context_curie="EFO:0001187",
        ),  # element-level only
    ]
    variants = pl.DataFrame({"variant_key": ["v1", "v2", "v3"], "gene_id": ["G"] * 3})
    table = strata(availability(_annotated(rows)), variants)
    assert dict(table.select("variant_key", "stratum").rows()) == {
        "v1": "rich", "v2": "sparse", "v3": "sparse",
    }  # fmt: skip


def test_alphagenome_purpose_follows_the_lab_modalities_it_fills() -> None:
    rows = [
        record(variant_key="v1", gene_id="G", context_curie="EFO:0001187"),  # MPRA present
        _absent("v2", "mpra", "not_covered"),  # genuine gap
        _absent("v3", "mpra", "query_failed"),  # retry, not a gap
    ]
    requests = alphagenome_requests(availability(_annotated(rows)))
    activity = requests.filter(pl.col("alphagenome_modality") == "alphagenome_activity")
    assert dict(activity.select("variant_key", "purpose").rows()) == {
        "v1": "calibration", "v2": "gap",
    }  # fmt: skip


def test_qtl_results_alone_do_not_make_a_variant_rich() -> None:
    rows = [
        record(
            variant_key="v1",
            gene_id="G",
            modality="eqtl",
            context_curie="UBERON:0001114",
            status="tested_null",
        ),
    ]
    variants = pl.DataFrame({"variant_key": ["v1"], "gene_id": ["G"]})
    table = strata(availability(_annotated(rows)), variants)
    assert table.row(0, named=True)["stratum"] == "sparse"


def test_out_of_scope_genes_are_counted_apart_from_the_strata() -> None:
    from regvar.l2_gaps.run import stratum_label_counts, with_scope

    strata_table = pl.DataFrame(
        {
            "variant_key": ["v1", "v2", "v3"],
            "gene_id": ["G_IN", "G_IN", "G_TRANSLATION"],
            "stratum": ["sparse", "sparse", "sparse"],
        }
    )
    panel = pl.DataFrame(
        {"gene_id": ["G_IN", "G_TRANSLATION"], "scope": ["in_scope", "translation"]}
    )
    variants = pl.DataFrame(
        {
            "variant_key": ["v1", "v2", "v3"],
            "gene_id": ["G_IN", "G_IN", "G_TRANSLATION"],
            "is_labelled": [True, True, True],
            "label": ["pathogenic", "benign", "pathogenic"],
        }
    )
    counts = stratum_label_counts(with_scope(strata_table, panel), variants)
    assert counts.select("stratum", "n_pathogenic", "n_benign").rows() == [
        ("out_of_scope", 1, 0),
        ("sparse", 1, 1),
    ]
