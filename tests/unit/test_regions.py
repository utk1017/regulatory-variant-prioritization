from __future__ import annotations

import polars as pl
import pytest

from regvar.config import RegionsConfig
from regvar.l0_intake.regions import classify, gene_windows, protein_or_splice_positions

# A toy minus-strand gene (like HBB): transcript 1000-2000, TSS at 2000.
# Exon 1: 1800-2000 (5'UTR 1950-2000, CDS 1800-1949); exon 2: 1000-1300 (CDS 1200-1300,
# 3'UTR 1000-1199). Intron: 1301-1799.
TRANSCRIPTS = pl.DataFrame(
    {
        "gene_id": ["G"],
        "gene_symbol": ["GENE"],
        "transcript_id": ["T"],
        "chrom": ["11"],
        "strand": ["-"],
        "start": [1000],
        "end": [2000],
        "tss": [2000],
        "tes": [1000],
    }
)
FEATURES = pl.DataFrame(
    {
        "gene_id": ["G"] * 6,
        "feature": ["exon", "five_prime_UTR", "CDS", "exon", "CDS", "three_prime_UTR"],
        "start": [1800, 1950, 1800, 1000, 1200, 1000],
        "end": [2000, 2000, 1949, 1300, 1300, 1199],
    }
)
CONFIG = RegionsConfig(promoter_bp=500, splice_window_bp=20, intron_proximal_bp=100)


@pytest.mark.parametrize(
    ("pos", "expected", "tss_distance"),
    [
        (2100, "promoter", -100),  # 100 bp upstream (minus strand: higher coordinate)
        (2600, "distal", -600),  # beyond the promoter window
        (1975, "utr5", 25),
        (1900, "coding", 100),
        (1100, "utr3", 900),
        (1310, "splice_adjacent", 690),  # 10 bp into the intron from exon 2
        (1390, "intron_proximal", 610),  # 90 bp from exon 2
        (1550, "intron_deep", 450),
        (900, "distal", 1100),  # downstream of the transcript end
    ],
)
def test_minus_strand_classes(pos: int, expected: str, tss_distance: int) -> None:
    positions = pl.DataFrame({"gene_id": ["G"], "chrom": ["11"], "pos": [pos]})
    row = classify(positions, TRANSCRIPTS, FEATURES, CONFIG).row(0, named=True)
    assert (row["region_class"], row["tss_distance"]) == (expected, tss_distance)


def test_plus_strand_promoter_is_upstream() -> None:
    plus = TRANSCRIPTS.with_columns(strand=pl.lit("+"), tss=pl.lit(1000), tes=pl.lit(2000))
    positions = pl.DataFrame({"gene_id": ["G", "G"], "chrom": ["11", "11"], "pos": [900, 2100]})
    rows = classify(positions, plus, FEATURES, CONFIG).sort("pos")
    assert rows["region_class"].to_list() == ["promoter", "distal"]
    assert rows["tss_distance"].to_list() == [-100, 1100]


def test_windows_extend_upstream_by_promoter() -> None:
    windows = gene_windows(TRANSCRIPTS, promoter_bp=500)
    assert windows.select("start", "end").row(0) == (1000, 2500)


def test_mask_catches_neighbouring_gene_coding_and_internal_splice_sites() -> None:
    # Gene G (minus strand, 1000-2000) as above, plus a neighbour N whose CDS covers 2100-2200,
    # i.e. G's promoter region.
    transcripts = pl.concat(
        [
            TRANSCRIPTS,
            pl.DataFrame(
                {
                    "gene_id": ["N"],
                    "gene_symbol": ["NBR"],
                    "transcript_id": ["TN"],
                    "chrom": ["11"],
                    "strand": ["+"],
                    "start": [2050],
                    "end": [2300],
                    "tss": [2050],
                    "tes": [2300],
                }
            ),
        ]
    )
    features = pl.concat(
        [
            FEATURES,
            pl.DataFrame(
                {
                    "gene_id": ["N", "N"],
                    "feature": ["exon", "CDS"],
                    "start": [2050, 2100],
                    "end": [2300, 2200],
                }
            ),
        ]
    )
    positions = pl.DataFrame({"chrom": ["11"] * 5, "pos": [2150, 2010, 1310, 1795, 990]})
    masked = protein_or_splice_positions(positions, transcripts, features, splice_window_bp=20)
    # 2150: neighbour's CDS; 1310 / 1795: internal splice zones of G.
    # 2010: next to G's TSS (outer end) and 990: past G's 3' end are NOT splice sites.
    assert sorted(masked["pos"].to_list()) == [1310, 1795, 2150]
