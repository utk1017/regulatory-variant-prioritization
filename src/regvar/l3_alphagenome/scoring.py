"""Run planned calls through a scorer, with concurrency, retries and a resumable cache."""

from __future__ import annotations

import random
import time
from collections.abc import Callable, Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

import polars as pl

from regvar.l3_alphagenome.cache import (
    CALL_KEYS,
    CALL_SCHEMA,
    SCORE_SCHEMA,
    CallStatus,
    ScoreCache,
    empty,
)

ScoreFn = Callable[[Mapping[str, Any]], pl.DataFrame]


@dataclass
class RunSummary:
    planned: int = 0
    already_done: int = 0
    attempted: int = 0
    ok: int = 0
    failed: int = 0
    errors: dict[str, int] = field(default_factory=dict)


@dataclass(frozen=True)
class Retry:
    max_attempts: int = 6
    base_seconds: float = 2.0
    cap_seconds: float = 120.0

    def delay(self, attempt: int) -> float:
        """Exponential backoff with jitter for the given (0-based) failed attempt."""
        return min(self.cap_seconds, self.base_seconds * 2.0**attempt) * (0.5 + random.random())


def _attempt(
    call: Mapping[str, Any],
    score: ScoreFn,
    retry: Retry,
    is_transient: Callable[[BaseException], bool],
    scrub: Callable[[str], str],
    sleep: Callable[[float], None],
) -> tuple[str, pl.DataFrame, str | None, int]:
    for attempt in range(retry.max_attempts):
        try:
            return CallStatus.OK, score(call), None, attempt + 1
        except Exception as error:
            if is_transient(error) and attempt + 1 < retry.max_attempts:
                sleep(retry.delay(attempt))
                continue
            message = scrub(f"{type(error).__name__}: {error}")[:500]
            return CallStatus.FAILED, empty(SCORE_SCHEMA), message, attempt + 1
    raise AssertionError("unreachable")


def run_calls(
    calls: pl.DataFrame,
    cache: ScoreCache,
    score: ScoreFn,
    *,
    sdk_version: str,
    workers: int = 5,
    batch_size: int = 200,
    retry: Retry | None = None,
    is_transient: Callable[[BaseException], bool] = lambda _: False,
    scrub: Callable[[str], str] = lambda text: text,
    limit: int | None = None,
    sleep: Callable[[float], None] = time.sleep,
    log: Callable[[str], None] = print,
) -> RunSummary:
    """Score every call not yet in the cache, in the order given, one cache shard per batch."""
    retry = retry or Retry()
    summary = RunSummary(planned=calls.height)
    todo = calls.join(cache.completed().select(CALL_KEYS), on=CALL_KEYS, how="anti")
    summary.already_done = calls.height - todo.height
    if limit is not None:
        todo = todo.head(limit)
    log(f"{summary.planned} calls planned, {summary.already_done} cached, {todo.height} to score")
    started = time.monotonic()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for offset in range(0, todo.height, batch_size):
            batch = todo.slice(offset, batch_size).to_dicts()
            results = list(
                pool.map(
                    lambda call: _attempt(call, score, retry, is_transient, scrub, sleep), batch
                )
            )
            now = datetime.now(UTC).isoformat(timespec="seconds")
            call_rows, score_frames = [], []
            for call, (status, rows, error, attempts) in zip(batch, results, strict=True):
                call_rows.append(
                    {
                        **{key: call[key] for key in CALL_KEYS},
                        "window_end": call["window_end"],
                        "status": status,
                        "error": error,
                        "n_rows": rows.height,
                        "attempts": attempts,
                        "sdk_version": sdk_version,
                        "scored_utc": now,
                    }
                )
                if rows.height:
                    score_frames.append(
                        rows.with_columns(**{key: pl.lit(call[key]) for key in CALL_KEYS})
                    )
                if error:
                    kind = error.split(":", 1)[0]
                    summary.errors[kind] = summary.errors.get(kind, 0) + 1
            scores = (
                pl.concat(score_frames, how="diagonal_relaxed")
                if score_frames
                else empty(SCORE_SCHEMA)
            )
            # explicit schema: an error message after 100 empty ones must not break inference
            call_schema = {k: v for k, v in CALL_SCHEMA.items() if k != "shard"}
            cache.write(pl.DataFrame(call_rows, schema=call_schema), scores)
            summary.attempted += len(batch)
            summary.ok += sum(r[0] == CallStatus.OK for r in results)
            summary.failed += sum(r[0] == CallStatus.FAILED for r in results)
            elapsed = time.monotonic() - started
            rate = summary.attempted / elapsed if elapsed else 0.0
            eta_h = (todo.height - summary.attempted) / rate / 3600 if rate else float("nan")
            log(
                f"{summary.attempted}/{todo.height} scored ({summary.failed} failed), "
                f"{rate:.2f} calls/s, ~{eta_h:.1f} h left"
            )
    return summary
