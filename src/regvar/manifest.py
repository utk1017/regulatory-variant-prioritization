"""Run manifests: every output records exactly what produced it.

A manifest is written next to each step's outputs. Downstream steps read it and refuse inputs
that are synthetic or degraded (e.g. built while a query failed) unless explicitly allowed.
"""

from __future__ import annotations

import hashlib
import os
from collections.abc import Iterable, Mapping
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

import regvar

SECRET_ENV_VARS = ("ALPHAGENOME_API_KEY",)
MANIFEST_NAME = "manifest.json"


class DataQuality(StrEnum):
    OK = "OK"
    DEGRADED = "DEGRADED"  # built despite failed/incomplete queries; not for downstream use


class Manifest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    step: str
    run_id: str
    created_utc: datetime = Field(default_factory=lambda: datetime.now(UTC))
    regvar_version: str = regvar.__version__
    code_sha256: str
    config_sha256: str | None = None
    inputs: dict[str, str] = Field(default_factory=dict)  # path -> sha256
    sources: dict[str, str] = Field(default_factory=dict)  # source name -> version
    outputs: dict[str, str] = Field(default_factory=dict)  # path -> sha256
    counts: dict[str, int] = Field(default_factory=dict)
    data_quality: DataQuality = DataQuality.OK
    is_synthetic: bool = False
    warnings: list[str] = Field(default_factory=list)


class UntrustedInputError(RuntimeError):
    """An input manifest is synthetic or degraded and the step may not consume it."""


def sha256_file(path: Path, chunk_size: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def code_sha256(package_dir: Path | None = None) -> str:
    """Hash of the regvar source tree, so outputs record exactly which code produced them."""
    root = package_dir or Path(regvar.__file__).resolve().parent
    digest = hashlib.sha256()
    for path in sorted(root.rglob("*.py")):
        digest.update(path.relative_to(root).as_posix().encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def new_manifest(
    step: str,
    run_id: str,
    *,
    config_path: Path | None = None,
    inputs: Iterable[Path] = (),
    sources: Mapping[str, str] | None = None,
) -> Manifest:
    return Manifest(
        step=step,
        run_id=run_id,
        code_sha256=code_sha256(),
        config_sha256=sha256_file(config_path) if config_path else None,
        inputs={str(path): sha256_file(path) for path in inputs},
        sources=dict(sources or {}),
    )


def _assert_no_secrets(text: str) -> None:
    for name in SECRET_ENV_VARS:
        value = os.environ.get(name, "")
        if len(value) >= 8 and value in text:
            raise RuntimeError(f"Refusing to write a manifest containing the value of ${name}")


def write_manifest(manifest: Manifest, directory: Path, outputs: Iterable[Path] = ()) -> Path:
    """Hash the step's outputs into the manifest and write it as ``directory/manifest.json``."""
    final = manifest.model_copy(
        update={"outputs": {str(path): sha256_file(path) for path in outputs}}
    )
    text = final.model_dump_json(indent=2)
    _assert_no_secrets(text)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / MANIFEST_NAME
    path.write_text(text + "\n", encoding="utf-8")
    return path


def read_manifest(directory: Path) -> Manifest:
    return Manifest.model_validate_json((directory / MANIFEST_NAME).read_text(encoding="utf-8"))


def require_trustworthy(manifest: Manifest, *, allow_degraded: bool = False) -> Manifest:
    if manifest.is_synthetic:
        raise UntrustedInputError(f"{manifest.step} output is synthetic (test data only)")
    if manifest.data_quality is DataQuality.DEGRADED and not allow_degraded:
        raise UntrustedInputError(
            f"{manifest.step} output is DEGRADED ({'; '.join(manifest.warnings) or 'no detail'}). "
            "Re-run the failed queries, or set allow_degraded: true to proceed knowingly."
        )
    return manifest
