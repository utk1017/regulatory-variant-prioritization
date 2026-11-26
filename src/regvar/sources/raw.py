"""Locate fetched raw files through their fetch record (never by guessing paths)."""

from __future__ import annotations

from pathlib import Path

from regvar.paths import DataLayout
from regvar.sources.fetch import FetchError, read_fetch_record


def raw_file(layout: DataLayout, source: str, filename: str) -> Path:
    record = read_fetch_record(layout, source)
    try:
        return Path(record.files[filename].path)
    except KeyError:
        raise FetchError(
            f"{source} fetch has no file {filename!r}; has {sorted(record.files)}"
        ) from None
