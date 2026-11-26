from __future__ import annotations

from pathlib import Path

import pytest

from regvar.manifest import (
    DataQuality,
    Manifest,
    UntrustedInputError,
    new_manifest,
    read_manifest,
    require_trustworthy,
    sha256_file,
    write_manifest,
)


def test_roundtrip_records_input_and_output_hashes(tmp_path: Path) -> None:
    source = tmp_path / "in.txt"
    source.write_text("input")
    output = tmp_path / "out.txt"
    output.write_text("output")
    manifest = new_manifest("l1", "v1", config_path=source, inputs=[source])
    write_manifest(manifest, tmp_path / "step", outputs=[output])

    loaded = read_manifest(tmp_path / "step")
    assert loaded.inputs == {str(source): sha256_file(source)}
    assert loaded.outputs == {str(output): sha256_file(output)}
    assert loaded.config_sha256 == sha256_file(source)
    assert len(loaded.code_sha256) == 64


def test_synthetic_inputs_are_refused() -> None:
    with pytest.raises(UntrustedInputError, match="synthetic"):
        require_trustworthy(Manifest(step="l2", run_id="t", code_sha256="x", is_synthetic=True))


def test_degraded_inputs_are_refused_unless_allowed() -> None:
    degraded = Manifest(
        step="l1",
        run_id="t",
        code_sha256="x",
        data_quality=DataQuality.DEGRADED,
        warnings=["gnomAD query failed"],
    )
    with pytest.raises(UntrustedInputError, match="gnomAD query failed"):
        require_trustworthy(degraded)
    assert require_trustworthy(degraded, allow_degraded=True) is degraded


def test_manifest_never_contains_the_api_key(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("ALPHAGENOME_API_KEY", "super-secret-key-123")
    leaky = Manifest(
        step="l3", run_id="t", code_sha256="x", warnings=["used key super-secret-key-123"]
    )
    with pytest.raises(RuntimeError, match="ALPHAGENOME_API_KEY"):
        write_manifest(leaky, tmp_path)
    assert not (tmp_path / "manifest.json").exists()
