"""Prediction windows: where to place AlphaGenome's input sequence around a variant.

The window is centred on the variant when that also holds the target gene. A distal element can
sit further from its gene than half a window (the ZRS is ~1 Mb from SHH), so the window then
shifts just enough to hold both. A gene longer than the window (DMD, 2.1 Mb) cannot fit whole:
the window then holds the variant and the gene's TSS, or failing that the stretch of gene
nearest the variant. Which of the three applied is recorded as a reliability covariate.

Coordinates: variant, gene and TSS positions are 1-based inclusive; windows are 0-based
half-open, as AlphaGenome's ``Interval`` expects.
"""

from __future__ import annotations

SEQUENCE_LENGTHS = {"16KB": 16_384, "100KB": 131_072, "500KB": 524_288, "1MB": 1_048_576}


class Coverage:
    FULL_GENE = "full_gene"
    TSS = "tss"  # the gene is too long; the window holds its TSS
    PARTIAL_GENE = "partial_gene"  # the window holds only the stretch of gene near the variant


def _fit(pos: int, lo: int, hi: int, width: int, margin: int) -> tuple[int, int] | None:
    """A window holding ``pos`` and [lo, hi] at least ``margin`` bp inside, centred if possible."""
    lowest = min(pos, lo) - 1 - margin  # 0-based start that still keeps the margin
    highest = max(pos, hi) + margin  # end (exclusive) that still keeps the margin
    if highest - lowest > width:
        return None
    start = min(max(pos - width // 2, highest - width), lowest)
    return start, start + width


def place_window(
    pos: int, gene_start: int, gene_end: int, tss: int, width: int, margin: int
) -> tuple[int, int, str] | None:
    """(start, end, coverage) for the best window, or None when the gene cannot be reached."""
    nearest = min(max(pos, gene_start), gene_end)  # the gene base closest to the variant
    for lo, hi, coverage in (
        (gene_start, gene_end, Coverage.FULL_GENE),
        (tss, tss, Coverage.TSS),
        (nearest, nearest, Coverage.PARTIAL_GENE),
    ):
        placed = _fit(pos, lo, hi, width, margin)
        if placed:
            return placed[0], placed[1], coverage
    return None
