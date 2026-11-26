"""A resumable, append-only cache of AlphaGenome calls.

Each batch of calls is written as two Parquet shards with a shared id: ``scores-<id>.parquet``
first, then ``calls-<id>.parquet``. A call counts as done only once its ``calls`` shard exists, so
a crash mid-batch loses that batch and nothing else. The cache is shared across runs and keyed by
model directory, variant, target gene, condition and window.
"""

from __future__ import annotations

import os
import uuid
from datetime import UTC, datetime
from pathlib import Path

import polars as pl

CALL_KEYS = ["variant_key", "gene_id", "condition", "window_start"]

CALL_SCHEMA = pl.Schema(
    {
        "variant_key": pl.Utf8(),
        "gene_id": pl.Utf8(),
        "condition": pl.Utf8(),
        "window_start": pl.Int64(),
        "window_end": pl.Int64(),
        "status": pl.Utf8(),  # ok / failed
        "error": pl.Utf8(),
        "n_rows": pl.Int64(),
        "attempts": pl.Int64(),
        "sdk_version": pl.Utf8(),
        "scored_utc": pl.Utf8(),
        "shard": pl.Utf8(),
    }
)

SCORE_SCHEMA = pl.Schema(
    {
        "variant_key": pl.Utf8(),
        "gene_id": pl.Utf8(),  # the target gene of the call
        "condition": pl.Utf8(),
        "window_start": pl.Int64(),
        "score_gene_id": pl.Utf8(),  # gene a gene-level score refers to; null for local scores
        "output_type": pl.Utf8(),
        "variant_scorer": pl.Utf8(),
        "track_name": pl.Utf8(),
        "track_strand": pl.Utf8(),
        "imputation_mode": pl.Utf8(),
        "raw_score": pl.Float64(),
        "shard": pl.Utf8(),
    }
)


class CallStatus:
    OK = "ok"
    FAILED = "failed"


def empty(schema: pl.Schema) -> pl.DataFrame:
    return pl.DataFrame(schema=schema)


def conform(frame: pl.DataFrame, schema: pl.Schema) -> pl.DataFrame:
    """Exactly the schema's columns, in order; missing ones become null."""
    return frame.select(
        pl.col(name).cast(dtype) if name in frame.columns else pl.lit(None, dtype=dtype).alias(name)
        for name, dtype in schema.items()
    )


class ScoreCache:
    def __init__(self, root: Path) -> None:
        self.root = root

    def _shards(self, kind: str) -> list[Path]:
        return sorted(self.root.glob(f"{kind}-*.parquet")) if self.root.exists() else []

    def calls(self) -> pl.DataFrame:
        """Every call attempt, latest last."""
        shards = self._shards("calls")
        if not shards:
            return empty(CALL_SCHEMA)
        return pl.concat([pl.read_parquet(p) for p in shards]).sort("scored_utc")

    def completed(self) -> pl.DataFrame:
        """The latest successful attempt of each call."""
        return (
            self.calls()
            .filter(pl.col("status") == CallStatus.OK)
            .unique(CALL_KEYS, keep="last", maintain_order=True)
        )

    def scan_scores(self) -> pl.LazyFrame:
        """Score rows of the latest successful attempt of each call, read lazily (the cache holds
        millions of track rows; callers filter and aggregate before collecting)."""
        done = self.completed().select(*CALL_KEYS, "shard")
        shards = [self.root / f"scores-{s}.parquet" for s in done["shard"].unique().sort()]
        shards = [p for p in shards if p.exists()]
        if not shards:
            return empty(SCORE_SCHEMA).with_columns(shard=pl.lit(None, pl.Utf8)).lazy()
        return pl.scan_parquet(shards).join(done.lazy(), on=[*CALL_KEYS, "shard"], how="semi")

    def scores(self) -> pl.DataFrame:
        """Score rows of the latest successful attempt of each call."""
        return self.scan_scores().collect()

    def write(self, calls: pl.DataFrame, scores: pl.DataFrame) -> str:
        """Persist one batch; returns the shard id."""
        self.root.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S")
        shard = f"{stamp}-{os.getpid()}-{uuid.uuid4().hex[:8]}"
        tag = pl.lit(shard).alias("shard")
        conform(scores, SCORE_SCHEMA).with_columns(tag).write_parquet(
            self.root / f"scores-{shard}.parquet"
        )
        conform(calls, CALL_SCHEMA).with_columns(tag).write_parquet(
            self.root / f"calls-{shard}.parquet"
        )
        return shard
