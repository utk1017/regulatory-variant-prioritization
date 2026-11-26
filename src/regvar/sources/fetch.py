"""Download registered source files and pin their content.

The first download of a URL records its sha256 in ``configs/sources.lock.json``. Every later
fetch must reproduce that hash, so a silently changed upstream file is an error, not a new
result. ``refresh=True`` accepts new content deliberately.
"""

from __future__ import annotations

import fcntl
import json
import time
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path

import httpx
from pydantic import BaseModel, ConfigDict

from regvar.config import Access, Source
from regvar.manifest import sha256_file
from regvar.paths import DataLayout

USER_AGENT = "regvar/0.2 (research pipeline)"
RETRIES = 3


class FetchError(RuntimeError):
    pass


class LockEntry(BaseModel):
    model_config = ConfigDict(extra="forbid")

    sha256: str
    bytes: int
    fetched_utc: datetime


class FetchedFile(BaseModel):
    model_config = ConfigDict(extra="forbid")

    url: str
    path: str
    sha256: str
    bytes: int


class FetchRecord(BaseModel):
    """Written to data/raw/<source>/manifest.json; the Snakemake target of `regvar fetch`."""

    model_config = ConfigDict(extra="forbid")

    source: str
    version: str
    licence: str
    files: dict[str, FetchedFile]
    fetched_utc: datetime


@contextmanager
def _locked(path: Path) -> Iterator[None]:
    """Serialise lock-file updates across parallel fetch jobs."""
    guard = path.with_suffix(path.suffix + ".guard")
    with guard.open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def read_lock(path: Path) -> dict[str, LockEntry]:
    if not path.exists():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    return {url: LockEntry.model_validate(entry) for url, entry in data.items()}


def _write_lock(path: Path, entries: dict[str, LockEntry]) -> None:
    payload = {url: entries[url].model_dump(mode="json") for url in sorted(entries)}
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def download(url: str, dest: Path, client: httpx.Client) -> None:
    """Stream ``url`` to ``dest`` atomically, retrying transient failures."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    partial = dest.with_name(dest.name + ".part")
    for attempt in range(1, RETRIES + 1):
        try:
            with client.stream("GET", url) as response:
                response.raise_for_status()
                with partial.open("wb") as handle:
                    for chunk in response.iter_bytes(1 << 20):
                        handle.write(chunk)
            partial.replace(dest)
            return
        except (httpx.TransportError, httpx.HTTPStatusError) as error:
            retryable = not isinstance(error, httpx.HTTPStatusError) or (
                error.response.status_code >= 500 or error.response.status_code == 429
            )
            if attempt == RETRIES or not retryable:
                partial.unlink(missing_ok=True)
                raise FetchError(f"Download failed for {url}: {error}") from error
            time.sleep(2**attempt)


def new_client() -> httpx.Client:
    return httpx.Client(
        follow_redirects=True,
        timeout=httpx.Timeout(60.0, read=600.0),
        headers={"User-Agent": USER_AGENT},
    )


def fetch_source(
    source: Source,
    layout: DataLayout,
    lock_path: Path,
    *,
    refresh: bool = False,
    client: httpx.Client | None = None,
) -> FetchRecord:
    """Download (or, for manual sources, verify) a source's files and pin their content."""
    if source.access not in (Access.DOWNLOAD, Access.MANUAL):
        raise FetchError(f"{source.name} is not fetched as files ({source.access.value})")
    if not source.files:
        raise FetchError(f"{source.name} has no files resolved yet ({source.version})")

    target = layout.raw(source.name, source.version)
    fetched: dict[str, FetchedFile] = {}
    owns_client = client is None
    http = client or new_client()
    try:
        for spec in source.files:
            dest = target / spec.filename
            key = spec.lock_key(source.name)
            if spec.url is None:
                if not dest.exists():
                    raise FetchError(
                        f"{source.name} is obtained manually ({source.homepage}). "
                        f"Place the file at {dest} and run `regvar fetch {source.name}` again."
                    )
            else:
                with _locked(lock_path):
                    pinned = read_lock(lock_path).get(key)
                up_to_date = pinned and dest.exists() and sha256_file(dest) == pinned.sha256
                if refresh or not up_to_date:
                    download(spec.url, dest, http)
            fetched[spec.filename] = _pin(key, dest, lock_path, refresh=refresh)
    finally:
        if owns_client:
            http.close()

    record = FetchRecord(
        source=source.name,
        version=source.version,
        licence=source.licence,
        files=fetched,
        fetched_utc=datetime.now(UTC),
    )
    manifest = layout.raw_manifest(source.name)
    manifest.parent.mkdir(parents=True, exist_ok=True)
    manifest.write_text(record.model_dump_json(indent=2) + "\n", encoding="utf-8")
    return record


def _pin(key: str, dest: Path, lock_path: Path, *, refresh: bool) -> FetchedFile:
    """Record the file's hash on first sight; afterwards require it to match."""
    digest, size = sha256_file(dest), dest.stat().st_size
    with _locked(lock_path):
        entries = read_lock(lock_path)
        pinned = entries.get(key)
        if pinned and pinned.sha256 != digest and not refresh:
            manual = key.startswith("manual:")
            if not manual:  # a user's own file is never deleted
                dest.unlink()
            what = "changed since it was pinned" if manual else "changed upstream"
            raise FetchError(
                f"{key} {what} (sha256 {digest[:12]} != pinned {pinned.sha256[:12]}). "
                "Bump the source version, or fetch with --refresh to accept the new content."
            )
        if pinned is None or pinned.sha256 != digest:
            entries[key] = LockEntry(sha256=digest, bytes=size, fetched_utc=datetime.now(UTC))
            _write_lock(lock_path, entries)
    return FetchedFile(url=key, path=str(dest), sha256=digest, bytes=size)


def read_fetch_record(layout: DataLayout, source: str) -> FetchRecord:
    path = layout.raw_manifest(source)
    if not path.exists():
        raise FetchError(f"{source} has not been fetched; run `regvar fetch {source}`")
    return FetchRecord.model_validate_json(path.read_text(encoding="utf-8"))
