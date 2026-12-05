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


@pytest.mark.parametrize("name", ["run_v1_1_calibrated", "run_v1_1_off"])
def test_design_runs_reuse_v1_data_and_differ_only_in_the_design(repo: Path, name: str) -> None:
    v1 = load_run_config(repo / "configs/run_v1.yaml")
    run = load_run_config(repo / f"configs/{name}.yaml")
    assert run.upstream_run == "v1" and run.seed == v1.seed  # same data, same gene folds
    assert run.run_for("l3") == "v1" and run.run_for("regional") == "v1"
    assert run.run_for("l4") == run.run_id
    assert run.model.stage1.calibrated_lab_groups == ("splicing_assay",)
    assert run.curated.unobservable_assays is not None
    assert run.measurement.gap_rule == ("off" if name.endswith("off") else "strict")
    same = {"clinvar", "regions", "variant_sets", "evidence", "alphagenome"}
    for section in same:
        assert getattr(run, section) == getattr(v1, section), section
    # Layer 6: the same fits (so --reuse-fits works); only the posterior and point rules differ
    assert run.calibration.posterior_from == "bootstrap_median" and run.calibration.monotone_points
    v1_rules = {"posterior_from": "full_fit", "monotone_points": False}
    assert run.calibration.model_copy(update=v1_rules) == v1.calibration
    assert run.model.stage2 == v1.model.stage2
    assert run.model.stage1.model_copy(update={"calibrated_lab_groups": ()}) == v1.model.stage1


def test_v1_config_keeps_every_later_switch_at_v1_behaviour(repo: Path) -> None:
    """New switches default to the old behaviour, so run_v1.yaml keeps meaning v1."""
    v1 = load_run_config(repo / "configs/run_v1.yaml")
    assert v1.upstream_run is None
    assert v1.measurement.gap_rule == "strict"
    assert v1.curated.unobservable_assays is None
    assert v1.model.stage1.calibrated_lab_groups == ()
    assert v1.calibration.posterior_from == "full_fit"
    assert not v1.calibration.monotone_points


def test_upstream_run_must_be_another_run(tmp_path: Path, repo: Path) -> None:
    data = yaml.safe_load((repo / "configs/run_v1.yaml").read_text())
    data["upstream_run"] = data["run_id"]
    path = tmp_path / "self.yaml"
    path.write_text(yaml.safe_dump(data))
    with pytest.raises(ValidationError, match="different run"):
        load_run_config(path)
