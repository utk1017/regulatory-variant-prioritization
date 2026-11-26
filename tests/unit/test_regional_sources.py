from __future__ import annotations

import json

import httpx
import polars as pl
import pytest

from regvar.sources import gnomad, reference


def test_merge_regions_joins_overlaps_and_neighbours() -> None:
    regions = pl.DataFrame(
        {"chrom": ["1", "1", "1", "2"], "start": [10, 15, 31, 5], "end": [20, 30, 40, 6]}
    )
    assert gnomad.merge_regions(regions).rows() == [("1", 10, 40), ("2", 5, 6)]


def test_chunking_covers_regions_exactly() -> None:
    regions = pl.DataFrame({"chrom": ["1"], "start": [1], "end": [250]})
    assert gnomad.chunk_regions(regions, 100) == [("1", 1, 100), ("1", 101, 200), ("1", 201, 250)]


def _gnomad_server(failures: int = 0) -> tuple[httpx.Client, list[dict[str, object]]]:
    seen: list[dict[str, object]] = []
    state = {"failures": failures}

    def handler(request: httpx.Request) -> httpx.Response:
        variables = json.loads(request.content)["variables"]
        seen.append(variables)
        if state["failures"]:
            state["failures"] -= 1
            return httpx.Response(200, json={"errors": [{"message": "rate limited"}]})
        start = variables["start"]
        return httpx.Response(
            200,
            json={
                "data": {
                    "region": {
                        "variants": [
                            {
                                "pos": start,
                                "ref": "A",
                                "alt": "G",
                                "genome": {"ac": 1, "an": 100, "af": 0.01},
                            },
                            {
                                "pos": start + 1,
                                "ref": "A",
                                "alt": "AT",
                                "genome": {"ac": 1, "an": 100, "af": 0.01},
                            },
                            {
                                "pos": start + 2,
                                "ref": "C",
                                "alt": "T",
                                "genome": None,
                            },  # exome-only
                        ]
                    }
                }
            },
        )

    return httpx.Client(transport=httpx.MockTransport(handler)), seen


def test_gnomad_keeps_genome_snvs_only(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("regvar.sources.gnomad.time.sleep", lambda _: None)
    client, seen = _gnomad_server()
    regions = pl.DataFrame({"chrom": ["11"], "start": [1000], "end": [1150]})
    table = gnomad.fetch_regions(regions, client, chunk_bp=100)
    assert [v["start"] for v in seen] == [1000, 1100]
    assert table["variant_key"].to_list() == ["11-1000-A-G", "11-1100-A-G"]
    assert table["af"].to_list() == [0.01, 0.01]


def test_gnomad_retries_then_fails_loudly(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("regvar.sources.gnomad.time.sleep", lambda _: None)
    regions = pl.DataFrame({"chrom": ["11"], "start": [1000], "end": [1050]})
    client, _ = _gnomad_server(failures=1)
    assert gnomad.fetch_regions(regions, client).height == 1  # one retry succeeds
    client, _ = _gnomad_server(failures=5)
    with pytest.raises(gnomad.GnomadQueryError, match="failed"):
        gnomad.fetch_regions(regions, client)


def test_reference_regions_serve_sequence() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        start, end = int(request.url.params["start"]), int(request.url.params["end"])
        return httpx.Response(200, json={"dna": "acgtacgtac"[start - 99 : end - 99]})

    client = httpx.Client(transport=httpx.MockTransport(handler))
    table = reference.fetch_regions(
        pl.DataFrame({"chrom": ["11"], "start": [100], "end": [109]}), client
    )
    source = reference.RegionSequences(table)
    assert source.fetch("chr11", 99, 102) == "ACG"  # 1-based 100..102
    with pytest.raises(KeyError):
        source.fetch("11", 200, 201)
