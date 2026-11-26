from __future__ import annotations

from pathlib import Path

import httpx
import pytest

from regvar.config import Access, Source, SourceFile
from regvar.paths import DataLayout
from regvar.sources.fetch import FetchError, fetch_source, read_fetch_record, read_lock

URL = "https://example.org/data/table.tsv"


class Upstream:
    """A fake HTTP server whose content and failures can be changed between fetches."""

    def __init__(self, body: bytes) -> None:
        self.body = body
        self.requests = 0
        self.fail_next = 0

    def handler(self, request: httpx.Request) -> httpx.Response:
        self.requests += 1
        if self.fail_next:
            self.fail_next -= 1
            return httpx.Response(503)
        return httpx.Response(200, content=self.body)

    def client(self) -> httpx.Client:
        return httpx.Client(transport=httpx.MockTransport(self.handler))


def _source(**overrides: object) -> Source:
    fields: dict[str, object] = {
        "name": "toy",
        "description": "toy table",
        "homepage": "https://example.org",
        "version": "v1",
        "licence": "CC0",
        "access": Access.DOWNLOAD,
        "used_by": ("l0",),
        "files": (SourceFile(url=URL),),
    }
    fields.update(overrides)
    return Source.model_validate(fields)


@pytest.fixture
def layout(tmp_path: Path) -> DataLayout:
    return DataLayout(tmp_path / "data")


@pytest.fixture
def lock(tmp_path: Path) -> Path:
    return tmp_path / "sources.lock.json"


def test_first_fetch_downloads_and_pins(layout: DataLayout, lock: Path) -> None:
    upstream = Upstream(b"a\tb\n")
    record = fetch_source(_source(), layout, lock, client=upstream.client())

    path = layout.raw("toy", "v1") / "table.tsv"
    assert path.read_bytes() == b"a\tb\n"
    assert read_lock(lock)[URL].sha256 == record.files["table.tsv"].sha256
    assert read_fetch_record(layout, "toy").files["table.tsv"].bytes == 4


def test_refetch_of_pinned_file_skips_download(layout: DataLayout, lock: Path) -> None:
    upstream = Upstream(b"same")
    fetch_source(_source(), layout, lock, client=upstream.client())
    fetch_source(_source(), layout, lock, client=upstream.client())
    assert upstream.requests == 1


def test_changed_upstream_is_an_error(layout: DataLayout, lock: Path) -> None:
    upstream = Upstream(b"original")
    fetch_source(_source(), layout, lock, client=upstream.client())
    (layout.raw("toy", "v1") / "table.tsv").unlink()
    upstream.body = b"silently changed"
    with pytest.raises(FetchError, match="changed upstream"):
        fetch_source(_source(), layout, lock, client=upstream.client())
    assert not (layout.raw("toy", "v1") / "table.tsv").exists()


def test_refresh_accepts_and_repins(layout: DataLayout, lock: Path) -> None:
    upstream = Upstream(b"original")
    first = fetch_source(_source(), layout, lock, client=upstream.client())
    upstream.body = b"new release"
    second = fetch_source(_source(), layout, lock, refresh=True, client=upstream.client())
    assert second.files["table.tsv"].sha256 != first.files["table.tsv"].sha256
    assert read_lock(lock)[URL].sha256 == second.files["table.tsv"].sha256


def test_transient_failures_are_retried(
    layout: DataLayout, lock: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("regvar.sources.fetch.time.sleep", lambda _: None)
    upstream = Upstream(b"ok")
    upstream.fail_next = 2
    fetch_source(_source(), layout, lock, client=upstream.client())
    assert upstream.requests == 3


def test_unresolved_sources_fail_clearly(layout: DataLayout, lock: Path) -> None:
    with pytest.raises(FetchError, match="no files resolved"):
        fetch_source(_source(files=()), layout, lock, client=Upstream(b"").client())


def test_named_files_override_url_basename() -> None:
    spec = SourceFile(url="https://example.org/download?format=csv", name="validity.csv")
    assert spec.filename == "validity.csv"
    assert SourceFile(url="https://example.org/x/file.tsv?raw=1").filename == "file.tsv"


def _manual(**overrides: object) -> Source:
    fields: dict[str, object] = {
        "name": "manualdb",
        "access": Access.MANUAL,
        "version": "manual",
        "files": (SourceFile(name="export.tsv"),),
    }
    return _source(**(fields | overrides))


def test_manual_source_explains_where_to_put_the_file(layout: DataLayout, lock: Path) -> None:
    with pytest.raises(FetchError, match="obtained manually") as error:
        fetch_source(_manual(), layout, lock)
    assert str(layout.raw("manualdb", "manual") / "export.tsv") in str(error.value)


def test_manual_source_is_pinned_once_placed(layout: DataLayout, lock: Path) -> None:
    path = layout.raw("manualdb", "manual") / "export.tsv"
    path.parent.mkdir(parents=True)
    path.write_text("chrom\tpos\n")
    record = fetch_source(_manual(), layout, lock)
    assert read_lock(lock)["manual:manualdb/export.tsv"].sha256 == record.files["export.tsv"].sha256
    path.write_text("chrom\tpos\nchanged\n")
    with pytest.raises(FetchError, match="changed"):
        fetch_source(_manual(), layout, lock)
    assert path.exists()  # a user's manual file is never deleted


def test_manual_files_must_not_have_urls() -> None:
    with pytest.raises(ValueError, match="manual files"):
        _manual(files=(SourceFile(url="https://example.org/x.tsv"),))
