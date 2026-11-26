"""GRCh38 reference sequence for panel regions, via the UCSC Genome Browser API."""

from __future__ import annotations

import httpx
import polars as pl

from regvar.genome import normalise_chrom
from regvar.sources.gnomad import merge_regions

API_URL = "https://api.genome.ucsc.edu/getData/sequence"


def fetch_regions(regions: pl.DataFrame, client: httpx.Client) -> pl.DataFrame:
    """Columns: chrom, start, end (1-based inclusive), sequence (upper case)."""
    rows = []
    for chrom, start, end in merge_regions(regions).rows():
        params = {"genome": "hg38", "chrom": f"chr{chrom}", "start": start - 1, "end": end}
        response = client.get(API_URL, params=params)
        response.raise_for_status()
        sequence = str(response.json()["dna"]).upper()
        if len(sequence) != end - start + 1:
            raise ValueError(f"UCSC returned {len(sequence)} bp for {chrom}:{start}-{end}")
        rows.append((chrom, start, end, sequence))
    return pl.DataFrame(rows, schema=["chrom", "start", "end", "sequence"], orient="row")


class RegionSequences:
    """A ``genome.SequenceSource`` backed by fetched region sequences."""

    def __init__(self, table: pl.DataFrame) -> None:
        self._regions: list[tuple[str, int, int, str]] = [
            (normalise_chrom(chrom), int(start), int(end), str(sequence))
            for chrom, start, end, sequence in table.select(
                "chrom", "start", "end", "sequence"
            ).rows()
        ]

    def fetch(self, chrom: str, start0: int, end0: int) -> str:
        name = normalise_chrom(chrom)
        for region_chrom, start, end, sequence in self._regions:
            if region_chrom == name and start - 1 <= start0 and end0 <= end:
                return sequence[start0 - (start - 1) : end0 - (start - 1)]
        raise KeyError(f"{chrom}:{start0 + 1}-{end0} is outside the fetched regions")
