from __future__ import annotations

import numpy as np
import polars as pl
import pytest

from regvar.l1_evidence.training import locate_utr3, training_set
from regvar.l3_alphagenome import plan
from regvar.sources import baselines

TRANSCRIPTS = pl.DataFrame(
    {
        "gene_id": ["GPLUS", "GMINUS"],
        "chrom": ["1", "1"],
        "strand": ["+", "-"],
        "tss": [1_000, 9_000],
    }
)
FEATURES = pl.DataFrame(
    {
        "gene_id": ["GPLUS", "GMINUS", "GPLUS"],
        "feature": ["three_prime_UTR", "three_prime_UTR", "exon"],
        "start": [2_000, 5_000, 1_000],
        "end": [2_100, 5_100, 2_100],
    }
)
EFFECTS = pl.DataFrame(
    {
        "variant_key": ["1-2050-A-G", "1-5050-C-T", "1-3000-G-A", "1-2060-T-C"],
        "chrom": ["1"] * 4,
        "pos": [2_050, 5_050, 3_000, 2_060],
        "ref": ["A", "C", "G", "T"],
        "alt": ["G", "T", "A", "C"],
        "cell_line": ["HEPG2"] * 4,
        "effect": [0.8, -0.1, 0.2, 0.1],
        "se": [0.1, 0.1, 0.1, 0.1],
        "pvalue": [1e-5, 0.5, 0.5, 0.5],
        "qvalue": [1e-4, 0.6, 0.6, 0.6],
    }
)
CONTEXT_MAP = pl.DataFrame(
    {
        "source": ["griesemer_mpra"],
        "source_context": ["HEPG2"],
        "context_curie": ["EFO:0001187"],
        "context_label": ["HepG2"],
        "species": ["human"],
    }
)


def test_training_variants_sit_in_mane_3utrs_with_signed_tss_distance() -> None:
    located = locate_utr3(EFFECTS, TRANSCRIPTS, FEATURES)
    by = {r["variant_key"]: r for r in located.iter_rows(named=True)}
    assert set(by) == {"1-2050-A-G", "1-5050-C-T", "1-2060-T-C"}  # 3000 is in no 3'UTR
    assert by["1-2050-A-G"]["tss_distance"] == 1_050  # plus strand: downstream positive
    assert by["1-5050-C-T"]["tss_distance"] == 3_950  # minus strand: measured from the TSS down
    assert by["1-5050-C-T"]["gene_id"] == "GMINUS"


def test_training_set_excludes_panel_variants_and_keeps_present_records() -> None:
    panel = pl.DataFrame({"variant_key": ["1-2060-T-C"]})
    variants, records = training_set(
        EFFECTS, TRANSCRIPTS, FEATURES, panel, CONTEXT_MAP, fdr=0.05, version="2021"
    )
    assert sorted(variants["variant_key"]) == ["1-2050-A-G", "1-5050-C-T"]
    status = dict(records.select("variant_key", "status").rows())
    assert status == {"1-2050-A-G": "observed_positive", "1-5050-C-T": "tested_null"}
    queue = plan.training_queue(records.with_columns(modality=pl.lit("mpra_utr")))
    assert set(queue["alphagenome_modality"]) == {"alphagenome_expression"}
    assert set(queue["purpose"]) == {"training"}


class FakeTabix:
    contigs = ("1",)

    def __init__(self, lines: list[str]) -> None:
        self.lines = lines
        self.queries: list[tuple[str, int, int]] = []

    def fetch(self, contig: str, start: int, end: int) -> list[str]:
        self.queries.append((contig, start, end))
        return [line for line in self.lines if start < int(line.split("\t")[1]) <= end]


def test_clusters_merge_nearby_positions() -> None:
    positions = pl.DataFrame({"chrom": ["1", "1", "1", "2"], "pos": [100, 5_000, 50_000, 7]})
    assert baselines.clusters(positions, gap=10_000) == [
        ("1", 100, 5_000),
        ("1", 50_000, 50_000),
        ("2", 7, 7),
    ]


def test_tabix_scores_match_position_and_alleles() -> None:
    tabix = FakeTabix(
        ["1\t100\tA\tG\t0.5\t12.3", "1\t100\tA\tT\t0.1\t2.0", "1\t200\tC\tT\t0.9\t25.0"]
    )
    variants = pl.DataFrame(
        {
            "variant_key": ["1-100-A-G", "1-200-C-A"],
            "chrom": ["1", "1"],
            "pos": [100, 200],
            "ref": ["A", "C"],
            "alt": ["G", "A"],
        }
    )
    scores = baselines.fetch_tabix(variants, "unused", baselines.CADD, open_tabix=lambda _: tabix)
    assert scores.rows() == [("1-100-A-G", 12.3)]  # 1-200 C>A is not in the file: no score
    assert tabix.queries == [("1", 99, 200)]


class _FakeAtlas:
    """Answers like the Atlas client: one variant missing, one timing out once."""

    def __init__(self) -> None:
        self.calls: dict[int, int] = {}

    def query_variant(self, variant: object, requested_scorers: list[str]) -> dict[str, object]:
        pos = int(variant.position)  # type: ignore[attr-defined]
        self.calls[pos] = self.calls.get(pos, 0) + 1
        if pos == 2:
            raise ValueError(f"Variant: chr1:{pos}:A>G not found. The position is unresolved.")
        if pos == 3 and self.calls[pos] == 1:
            raise TimeoutError("deadline exceeded")
        if pos == 4:
            raise ValueError("Invalid scorer")
        return {"track": np.array([0.1, -0.5 * pos, 0.2])}


def test_avi_skips_variants_the_atlas_lacks_and_retries_timeouts() -> None:
    rows = {"chrom": ["1"] * 3, "pos": [1, 2, 3], "ref": ["A"] * 3, "alt": ["G"] * 3}
    variants = pl.DataFrame({"variant_key": ["a", "b", "c"], **rows})
    atlas = _FakeAtlas()
    waits: list[float] = []
    table, absent = baselines.fetch_avi(
        variants, "s", "", workers=1, client=atlas, wait=waits.append
    )
    assert dict(table.rows()) == {"a": -0.5, "c": -1.5}
    assert absent == 1 and atlas.calls[3] == 2 and waits == [2.0]
    bad = pl.DataFrame(
        {"variant_key": ["d"], "chrom": ["1"], "pos": [4], "ref": ["A"], "alt": ["G"]}
    )
    with pytest.raises(ValueError, match="Invalid scorer"):
        baselines.fetch_avi(bad, "s", "", workers=1, client=atlas, wait=waits.append)
