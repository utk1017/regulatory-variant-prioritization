"""gnomAD v4.1 genome variants for panel regions, via the gnomAD GraphQL API.

The API is rate limited (about 10 requests per minute), so regions are merged, split into
chunks and queried with a pause between requests. A failed chunk is an error, never a gap.
"""

from __future__ import annotations

import time
from typing import Any

import httpx
import polars as pl

from regvar.genome import is_snv_expr, variant_key_expr

API_URL = "https://gnomad.broadinstitute.org/api"
DATASET = "gnomad_r4"
_QUERY = """
query Region($chrom: String!, $start: Int!, $stop: Int!) {
  region(chrom: $chrom, start: $start, stop: $stop, reference_genome: GRCh38) {
    variants(dataset: gnomad_r4) { pos ref alt genome { ac an af } }
  }
}
"""


class GnomadQueryError(RuntimeError):
    pass


def merge_regions(regions: pl.DataFrame) -> pl.DataFrame:
    """Merge overlapping or adjacent chrom/start/end intervals."""
    merged: list[tuple[str, int, int]] = []
    for chrom, start, end in regions.sort("chrom", "start").select("chrom", "start", "end").rows():
        if merged and merged[-1][0] == chrom and start <= merged[-1][2] + 1:
            merged[-1] = (chrom, merged[-1][1], max(merged[-1][2], end))
        else:
            merged.append((chrom, start, end))
    return pl.DataFrame(merged, schema=["chrom", "start", "end"], orient="row")


def chunk_regions(regions: pl.DataFrame, chunk_bp: int) -> list[tuple[str, int, int]]:
    chunks = []
    for chrom, start, end in merge_regions(regions).rows():
        for chunk_start in range(start, end + 1, chunk_bp):
            chunks.append((chrom, chunk_start, min(chunk_start + chunk_bp - 1, end)))
    return chunks


def query_chunk(client: httpx.Client, chrom: str, start: int, stop: int) -> list[dict[str, Any]]:
    response = client.post(
        API_URL,
        json={"query": _QUERY, "variables": {"chrom": chrom, "start": start, "stop": stop}},
    )
    response.raise_for_status()
    payload = response.json()
    if payload.get("errors"):
        raise GnomadQueryError(f"{chrom}:{start}-{stop}: {payload['errors']}")
    variants: list[dict[str, Any]] = payload["data"]["region"]["variants"]
    return variants


def fetch_regions(
    regions: pl.DataFrame,
    client: httpx.Client,
    *,
    chunk_bp: int = 50_000,
    pause_s: float = 6.5,
    retries: int = 3,
) -> pl.DataFrame:
    """Genome SNVs in the regions. Columns: variant_key, chrom, pos, ref, alt, ac, an, af."""
    rows: list[dict[str, Any]] = []
    for i, (chrom, start, stop) in enumerate(chunk_regions(regions, chunk_bp)):
        if i:
            time.sleep(pause_s)
        for attempt in range(1, retries + 1):
            try:
                variants = query_chunk(client, chrom, start, stop)
                break
            except (httpx.HTTPError, GnomadQueryError) as error:
                if attempt == retries:
                    region = f"{chrom}:{start}-{stop}"
                    raise GnomadQueryError(f"gnomAD query failed for {region}") from error
                time.sleep(pause_s * 2**attempt)
        rows.extend(
            {"chrom": chrom, "pos": v["pos"], "ref": v["ref"], "alt": v["alt"], **v["genome"]}
            for v in variants
            if v["genome"] is not None
        )
    schema = {
        "chrom": pl.Utf8,
        "pos": pl.Int64,
        "ref": pl.Utf8,
        "alt": pl.Utf8,
        "ac": pl.Int64,
        "an": pl.Int64,
        "af": pl.Float64,
    }
    table = pl.DataFrame(rows, schema=schema)
    return (
        table.filter(is_snv_expr())
        .with_columns(variant_key=variant_key_expr())
        .unique("variant_key")
        .select("variant_key", "chrom", "pos", "ref", "alt", "ac", "an", "af")
        .sort("chrom", "pos")
    )
