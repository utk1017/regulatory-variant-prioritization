"""Baseline scores at panel variant positions (network step, used only by the evaluation).

- CADD v1.7 (GRCh38): remote tabix, PHRED column.
- regBase (GRCh37): remote tabix after lifting each variant to GRCh37.
- AVI (AlphaGenome Variant Impact): AlphaGenome Atlas API. Flagged in every report: it was
  trained on allele-frequency labels, so it is circular against frequency-based benign labels.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

COMPLEMENT = str.maketrans("ACGT", "TGCA")


@dataclass(frozen=True)
class TabixSpec:
    """0-based column indices in the tabix file; positions are 1-based."""

    chrom: int
    pos: int
    ref: int
    alt: int
    score: int
    chrom_prefix: str = ""


CADD = TabixSpec(chrom=0, pos=1, ref=2, alt=3, score=5)  # Chrom Pos Ref Alt RawScore PHRED
# regBase: the column layout is pinned together with its URL in configs/sources.yaml.
REGBASE: TabixSpec | None = None


def clusters(positions: pl.DataFrame, gap: int = 10_000) -> list[tuple[str, int, int]]:
    """Merge positions on each chromosome into spans no more than ``gap`` bp apart."""
    spans: list[tuple[str, int, int]] = []
    for (chrom,), group in positions.sort("chrom", "pos").group_by("chrom", maintain_order=True):
        start = end = None
        for pos in group["pos"].to_list():
            if start is None or end is None:
                start = end = pos
            elif pos - end > gap:
                spans.append((str(chrom), start, end))
                start = end = pos
            else:
                end = pos
        if start is not None and end is not None:
            spans.append((str(chrom), start, end))
    return spans


def _lift(variants: pl.DataFrame, chain: Path) -> pl.DataFrame:
    """GRCh38 -> GRCh37 for SNVs: single same-chromosome hits; minus-strand hits complemented."""
    from pyliftover import LiftOver

    lift = LiftOver(str(chain))
    rows = []
    for key, chrom, pos, ref, alt in variants.select(
        "variant_key", "chrom", "pos", "ref", "alt"
    ).rows():
        hits = lift.convert_coordinate(f"chr{chrom}", pos - 1) or []
        if len(hits) != 1 or hits[0][0] != f"chr{chrom}":
            continue
        _, pos0, strand, _ = hits[0]
        if strand == "-":
            ref, alt = ref.translate(COMPLEMENT), alt.translate(COMPLEMENT)
        rows.append((key, str(chrom), int(pos0) + 1, ref, alt))
    return pl.DataFrame(
        rows,
        schema={
            "variant_key": pl.Utf8,
            "chrom": pl.Utf8,
            "pos": pl.Int64,
            "ref": pl.Utf8,
            "alt": pl.Utf8,
        },
        orient="row",
    )


def fetch_tabix(
    variants: pl.DataFrame,
    url: str,
    spec: TabixSpec,
    *,
    chain: Path | None = None,
    open_tabix: Callable[[str], Any] | None = None,
) -> pl.DataFrame:
    """variant_key, score for variants found in a remote tabix file (lifted first if ``chain``)."""
    import pysam

    query = (
        _lift(variants, chain)
        if chain
        else variants.select("variant_key", "chrom", "pos", "ref", "alt")
    )
    wanted = {
        (chrom, pos, ref, alt): key
        for key, chrom, pos, ref, alt in query.select(
            "variant_key", "chrom", "pos", "ref", "alt"
        ).rows()
    }
    handle = (open_tabix or pysam.TabixFile)(url)
    contigs = set(getattr(handle, "contigs", []) or [])
    found: dict[str, float] = {}
    for chrom, start, end in clusters(query.select("chrom", "pos")):
        contig = f"{spec.chrom_prefix}{chrom}"
        if contigs and contig not in contigs:
            continue
        for line in handle.fetch(contig, start - 1, end):
            fields = line.split("\t")
            site = (chrom, int(fields[spec.pos]), fields[spec.ref], fields[spec.alt])
            if site in wanted:
                found[wanted[site]] = float(fields[spec.score])
    return pl.DataFrame(
        {"variant_key": list(found), "score": list(found.values())},
        schema={"variant_key": pl.Utf8, "score": pl.Float64},
    )


def _max_abs(scores: Iterable[Any]) -> float | None:
    values = [np.asarray(getattr(a, "X", a), dtype=float).ravel() for a in scores]
    flat = np.concatenate(values) if values else np.array([])
    flat = flat[np.isfinite(flat)]
    return float(flat[np.argmax(np.abs(flat))]) if flat.size else None


ATLAS_RETRIES = 5


def fetch_avi(
    variants: pl.DataFrame,
    scorer: str,
    api_key: str,
    workers: int = 8,
    client: Any = None,
    wait: Callable[[float], None] = time.sleep,
) -> tuple[pl.DataFrame, int]:
    """variant_key, score from the AlphaGenome Atlas (largest-magnitude value returned).

    Returns the scores and the number of variants the Atlas does not hold (it answers "not
    found", e.g. at positions its reference leaves unresolved): those stay unscored, which the
    evaluation counts against the baseline. Timeouts and unavailable / rate-limited calls are
    retried; any other error stops the fetch (a failed query is never a gap).
    """
    import grpc
    from alphagenome.data import genome

    if client is None:
        from alphagenome.atlas import atlas

        client = atlas.create(api_key)
    transient = (grpc.StatusCode.UNAVAILABLE, grpc.StatusCode.RESOURCE_EXHAUSTED)

    def one(row: tuple[str, str, int, str, str]) -> tuple[str, float | None, bool]:
        key, chrom, pos, ref, alt = row
        variant = genome.Variant(f"chr{chrom}", int(pos), ref, alt)
        for attempt in range(ATLAS_RETRIES + 1):
            try:
                result = client.query_variant(variant, requested_scorers=[scorer])
                return key, _max_abs(result.values()), False
            except ValueError as error:  # INVALID_ARGUMENT or NOT_FOUND
                if "not found" in str(error).lower():
                    return key, None, True
                raise
            except (TimeoutError, grpc.RpcError) as error:
                retry = isinstance(error, TimeoutError) or (
                    isinstance(error, grpc.Call) and error.code() in transient
                )
                if not retry or attempt == ATLAS_RETRIES:
                    raise
                wait(2.0 ** (attempt + 1))
        raise AssertionError("unreachable")

    rows = variants.select("variant_key", "chrom", "pos", "ref", "alt").unique("variant_key").rows()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        answers = list(pool.map(one, rows))
    results = [(key, score) for key, score, _ in answers if score is not None]
    absent = sum(missing for _, _, missing in answers)
    if not results and rows:
        raise RuntimeError(
            f"the Atlas returned no {scorer!r} scores: check evaluation.avi_scorer in the config"
        )
    table = pl.DataFrame(
        {"variant_key": [k for k, _ in results], "score": [s for _, s in results]},
        schema={"variant_key": pl.Utf8, "score": pl.Float64},
    )
    return table, absent
