from __future__ import annotations

import polars as pl
import pytest

from regvar.config import RegionsConfig
from regvar.l0_intake.variant_sets import (
    assemble,
    clinvar_variants,
    in_scope,
    label_counts,
    panel_regions,
    population_sample,
    saturation_variants,
)
from tests.unit.test_regions import FEATURES, TRANSCRIPTS

CONFIG = RegionsConfig(promoter_bp=500, splice_window_bp=20, intron_proximal_bp=100)
PANEL = pl.DataFrame(
    {
        "gene_id": ["G"],
        "gene_symbol": ["GENE"],
        "kircher_element": ["E1"],
        "extra_regions": ["11:5000-5100"],
    }
)


def _snv(pos: int, alt: str = "G") -> dict[str, object]:
    return {"variant_key": f"11-{pos}-A-{alt}", "chrom": "11", "pos": pos, "ref": "A", "alt": alt}


def test_panel_regions_combine_window_and_curated_elements() -> None:
    regions = panel_regions(PANEL, TRANSCRIPTS, promoter_bp=500)
    assert regions.select("start", "end", "kind").rows() == [
        (1000, 2500, "window"),
        (5000, 5100, "extra"),
    ]


def test_panel_regions_require_a_mane_transcript() -> None:
    orphan = PANEL.with_columns(gene_id=pl.lit("NOPE"), extra_regions=pl.lit(""))
    with pytest.raises(ValueError, match="without a MANE"):
        panel_regions(orphan, TRANSCRIPTS, promoter_bp=500)


def test_clinvar_assignment_needs_gene_name_in_window_but_not_in_curated_element() -> None:
    regions = panel_regions(PANEL, TRANSCRIPTS, promoter_bp=500)
    clinvar = pl.DataFrame(
        [
            _snv(2100) | {"gene_symbols": ["GENE"], "label": "pathogenic"},
            _snv(2200) | {"gene_symbols": ["OTHER"], "label": "pathogenic"},  # not named: dropped
            _snv(5050) | {"gene_symbols": ["LMBR1"], "label": "pathogenic"},  # curated element
            _snv(2300) | {"gene_symbols": ["GENE"], "label": None},  # unclassified: dropped
        ]
    ).with_columns(clinvar_id=pl.lit("1"), review_stars=pl.lit(1), clnsig=pl.lit("x"))
    assigned = clinvar_variants(clinvar, regions)
    assert sorted(assigned["pos"].to_list()) == [2100, 5050]


def test_in_scope_drops_coding_and_splice_adjacent_positions() -> None:
    variants = pl.DataFrame([_snv(p) for p in (2100, 1975, 1900, 1310, 1550)]).with_columns(
        gene_id=pl.lit("G")
    )
    kept = in_scope(variants, TRANSCRIPTS, FEATURES, CONFIG).sort("pos")
    # 1900 coding, 1310 splice-adjacent; 1550 deep intron, 1975 5'UTR, 2100 promoter remain
    assert kept.select("pos", "region_class").rows() == [
        (1550, "intron_deep"),
        (1975, "utr5"),
        (2100, "promoter"),
    ]


def test_saturation_takes_only_panel_elements() -> None:
    kircher = pl.DataFrame([_snv(2100) | {"element": "E1"}, _snv(2101) | {"element": "OTHER"}])
    assert saturation_variants(kircher, PANEL)["pos"].to_list() == [2100]


def test_population_sample_excludes_clinvar_and_is_reproducible() -> None:
    gnomad = pl.DataFrame([_snv(p) for p in range(2001, 2101)]).with_columns(gene_id=pl.lit("G"))
    clinvar = gnomad.head(10)
    regions = panel_regions(PANEL, TRANSCRIPTS, promoter_bp=500)
    first = population_sample(gnomad, regions, clinvar, per_gene=20, seed=7)
    # the same sample whatever the input row order (joins upstream do not keep order)
    again = population_sample(gnomad.reverse(), regions, clinvar, per_gene=20, seed=7)
    shuffled = population_sample(
        gnomad.sample(fraction=1.0, shuffle=True, seed=3), regions, clinvar, per_gene=20, seed=7
    )
    assert first.height == 20
    assert sorted(first["variant_key"]) == sorted(again["variant_key"])
    assert sorted(first["variant_key"]) == sorted(shuffled["variant_key"])
    assert not set(first["variant_key"]) & set(clinvar["variant_key"])


def test_assemble_flags_overlapping_set_membership() -> None:
    def classified(rows: list[dict[str, object]]) -> pl.DataFrame:
        return pl.DataFrame(rows).with_columns(
            gene_id=pl.lit("G"), region_class=pl.lit("promoter"), tss_distance=pl.lit(-100)
        )

    clinvar = classified(
        [_snv(2100) | {"label": "pathogenic"}, _snv(2101) | {"label": "vus"}]
    ).with_columns(clinvar_id=pl.lit("1"), review_stars=pl.lit(2), clnsig=pl.lit("x"))
    saturation = classified([_snv(2100) | {"element": "E1"}, _snv(2102) | {"element": "E1"}])
    population = classified([_snv(2103)])
    variants = assemble(clinvar, saturation, population)
    flags = {
        row["pos"]: (row["is_labelled"], row["is_vus"], row["is_saturation"], row["is_population"])
        for row in variants.iter_rows(named=True)
    }
    assert flags == {
        2100: (True, False, True, False),  # labelled AND measured by MPRA
        2101: (False, True, False, False),
        2102: (False, False, True, False),
        2103: (False, False, False, True),
    }
    counts = label_counts(variants)
    assert counts.select("mpra", "n_pathogenic", "n_benign").rows() == [(True, 1, 0)]
