from __future__ import annotations

from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from regvar.config import Access, load_run_config, load_sources
from regvar.schema import MODALITIES

STEPS = {"l0", "l1", "l2", "l3", "l4", "l5", "l6", "l7", "evaluate"}


def test_run_config_loads(repo: Path) -> None:
    config = load_run_config(repo / "configs/run_v1.yaml")
    assert config.genome_build == "GRCh38"
    assert config.clinvar.release == "2026-11"


def test_run_config_rejects_unknown_keys(tmp_path: Path, repo: Path) -> None:
    data = yaml.safe_load((repo / "configs/run_v1.yaml").read_text())
    data["typo_field"] = 1
    path = tmp_path / "bad.yaml"
    path.write_text(yaml.safe_dump(data))
    with pytest.raises(ValidationError):
        load_run_config(path)


def test_sources_registry_is_consistent(repo: Path) -> None:
    sources = load_sources(repo / "configs/sources.yaml").sources
    for source in sources:
        assert set(source.used_by) <= STEPS, source.name
        assert source.homepage.startswith("https://"), source.name
        assert all(f.url.startswith("https://") for f in source.files if f.url), source.name
        if source.access not in (Access.DOWNLOAD, Access.MANUAL):
            assert not source.files, source.name
    assert {s.name for s in sources if s.regional} >= {"gnomad", "reference", "phylop"}


def test_alphagenome_is_registered_as_non_commercial(repo: Path) -> None:
    source = load_sources(repo / "configs/sources.yaml").get("alphagenome")
    assert "non-commercial" in source.licence
    assert "alphagenome_activity" in MODALITIES


def test_duplicate_sources_are_rejected(tmp_path: Path, repo: Path) -> None:
    data = yaml.safe_load((repo / "configs/sources.yaml").read_text())
    data["sources"].append(data["sources"][0])
    path = tmp_path / "dup.yaml"
    path.write_text(yaml.safe_dump(data))
    with pytest.raises(ValueError, match="Duplicate"):
        load_sources(path)
