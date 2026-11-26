from __future__ import annotations

from pathlib import Path

import polars as pl
import pysam

from regvar.ontology import Ontology
from regvar.sources import eqtl_catalogue

METADATA = """\
study_id\tdataset_id\tstudy_label\tsample_group\ttissue_id\ttissue_label\tcondition_label\tsample_size\tquant_method\tpmid\tstudy_type
QTS1\tQTD1\tGTEx\tliver\tUBERON_0001114\tliver\tnaive\t200\tge\t1\tbulk
QTS1\tQTD2\tGTEx\tliver\tUBERON_0001114\tliver\tnaive\t200\tleafcutter\t1\tbulk
QTS1\tQTD3\tGTEx\tbrain\tUBERON_0000955\tbrain\tnaive\t300\tge\t1\tbulk
QTS1\tQTD4\tGTEx\tliver\tUBERON_0001114\tliver\tLPS_6h\t200\tge\t1\tbulk
QTS1\tQTD5\tGTEx\tliver\tUBERON_0001114\tliver\tnaive\t200\texon\t1\tbulk
"""


def _ontology() -> Ontology:
    return Ontology(
        [{"UBERON:0001114": {"UBERON:0002107"}, "UBERON:0002107": set(), "UBERON:0000955": set()}]
    )


def _metadata(tmp_path: Path) -> pl.DataFrame:
    path = tmp_path / "meta.tsv"
    path.write_text(METADATA, encoding="utf-8")
    return eqtl_catalogue.parse_metadata(path)


def test_metadata_keeps_naive_expression_and_splicing(tmp_path: Path) -> None:
    metadata = _metadata(tmp_path)
    assert sorted(metadata["dataset_id"]) == ["QTD1", "QTD2", "QTD3"]
    assert (
        metadata.filter(pl.col("dataset_id") == "QTD1")["tissue_curie"].item() == "UBERON:0001114"
    )


def test_selection_uses_ontology_relevance(tmp_path: Path) -> None:
    contexts = pl.DataFrame(
        {"gene_id": ["LDLR"], "context_curie": ["UBERON:0002107"], "relevance": ["primary"]}
    )
    selection = eqtl_catalogue.select_datasets(_metadata(tmp_path), contexts, _ontology(), 4)
    assert sorted(selection["dataset_id"]) == ["QTD1", "QTD2"]  # brain is not related to liver


def test_fetch_matches_gene_and_alleles_and_keeps_best_intron(tmp_path: Path) -> None:
    lines = [
        # molecular_trait_id chrom pos ref alt variant ma_samples maf pvalue beta se type ac an r2
        # molecular_trait_object_id gene_id median_tpm rsid
        "LDLR\t19\t1000\tA\tG\tchr19_1000_A_G\t10\t0.2\t1e-8\t0.5\t0.1\tSNP\t80\t400\tNA\tLDLR\tLDLR\t5\trs1",
        "OTHER\t19\t1000\tA\tG\tchr19_1000_A_G\t10\t0.2\t1e-30\t2.0\t0.1\tSNP\t80\t400\tNA\tOTHER\tOTHER\t5\trs1",
        "LDLR\t19\t1000\tA\tC\tchr19_1000_A_C\t10\t0.2\t1e-30\t2.0\t0.1\tSNP\t80\t400\tNA\tLDLR\tLDLR\t5\trs2",
        "LDLR\t19\t2000\tT\tC\tchr19_2000_T_C\t10\t0.3\t0.6\t0.01\t0.1\tSNP\t80\t400\tNA\tLDLR\tLDLR\t5\trs3",
    ]  # fmt: skip
    plain = tmp_path / "QTD1.tsv"
    plain.write_text("\n".join(lines) + "\n", encoding="utf-8")
    compressed = tmp_path / "QTD1.all.tsv.gz"
    pysam.tabix_compress(str(plain), str(compressed), force=True)
    pysam.tabix_index(
        str(compressed), seq_col=1, start_col=2, end_col=2, zerobased=False, force=True
    )

    common = pl.DataFrame(
        {"variant_key": ["19-1000-A-G", "19-2000-T-C", "19-9000-G-A"], "gene_id": ["LDLR"] * 3,
         "chrom": ["19"] * 3, "pos": [1000, 2000, 9000], "ref": ["A", "T", "G"],
         "alt": ["G", "C", "A"]}
    )  # fmt: skip
    selection = pl.DataFrame(
        {"gene_id": ["LDLR"], "dataset_id": ["QTD1"], "study_id": ["QTS1"], "quant_method": ["ge"],
         "tissue_curie": ["UBERON:0001114"], "tissue_label": ["liver"], "sample_size": [200]}
    )  # fmt: skip
    table = eqtl_catalogue.fetch(common, selection, str(tmp_path / "{dataset_id}.all.tsv.gz"))
    assert table.select("variant_key", "beta", "pvalue").rows() == [
        ("19-1000-A-G", 0.5, 1e-8),  # other gene and other allele ignored
        ("19-2000-T-C", 0.01, 0.6),  # present but non-significant: a tested-null
    ]


def test_datasets_without_full_sumstats_are_dropped() -> None:
    import httpx

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(404 if "QTD2" in request.url.path else 200)

    selection = pl.DataFrame({"dataset_id": ["QTD1", "QTD2"], "study_id": ["QTS1", "QTS1"]})
    client = httpx.Client(transport=httpx.MockTransport(handler))
    kept, dropped = eqtl_catalogue.with_full_sumstats(
        selection, "https://example.org/{study_id}/{dataset_id}.all.tsv.gz", client
    )
    assert kept["dataset_id"].to_list() == ["QTD1"]
    assert dropped == ["QTD2"]
