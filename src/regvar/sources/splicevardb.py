"""SpliceVarDB (Sullivan et al., AJHG 2024): experimentally tested splicing variants.

Read from the UCSC Genome Browser's copy (hg38 bigLolly ``SVDB.bb``, Nov 2024 release), which the
SpliceVarDB authors converted for UCSC: the same data without registration. Each item is one
variant: its position, a name (usually transcript HGVS, e.g. ``NM_001042492.3:c.205-19T>A``,
otherwise an rsID or chrom:pos) and the classification in the score field.

Alleles are taken from the HGVS name, which is written on the transcript strand; items whose name
carries no alleles cannot be matched to an allele and are dropped.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from pathlib import Path

import polars as pl

CLASSIFICATION = {3: "splice_altering", 2: "low_frequency", 1: "normal", 0: "conflicting"}
_ALLELES = re.compile(r"([ACGT])>([ACGT])$")

Entry = tuple[str, int, int, str]  # chrom, bed start, bed end, remaining bigBed fields


def parse_entries(entries: Iterable[Entry]) -> pl.DataFrame:
    """Columns: chrom (no 'chr'), pos (1-based), hgvs, tx_ref, tx_alt (transcript strand),
    classification. Items without alleles in their name are left out."""
    rows = []
    for chrom, _start, end, rest in entries:
        fields = rest.split("\t")
        name, score = fields[0], int(fields[1])
        alleles = _ALLELES.search(name)
        if alleles is None:
            continue
        rows.append(
            (
                chrom.removeprefix("chr"),
                end,
                name,
                alleles.group(1),
                alleles.group(2),
                CLASSIFICATION.get(score, f"unknown_{score}"),
            )
        )
    return pl.DataFrame(
        rows,
        schema={
            "chrom": pl.Utf8,
            "pos": pl.Int64,
            "hgvs": pl.Utf8,
            "tx_ref": pl.Utf8,
            "tx_alt": pl.Utf8,
            "classification": pl.Utf8,
        },
        orient="row",
    )


def parse(path: Path) -> pl.DataFrame:
    """Read every item of the bigLolly file (see ``parse_entries`` for the columns)."""
    import pyBigWig

    handle = pyBigWig.open(str(path))
    try:
        entries = [
            (chrom, start, end, rest)
            for chrom, length in handle.chroms().items()
            for start, end, rest in (handle.entries(chrom, 0, length) or [])
        ]
    finally:
        handle.close()
    return parse_entries(entries)
