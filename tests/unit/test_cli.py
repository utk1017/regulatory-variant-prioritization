from __future__ import annotations

import re
from pathlib import Path

import pytest
from typer.testing import CliRunner

from regvar.cli import app

runner = CliRunner()
ANSI = re.compile(r"\x1b\[[0-9;]*m")


def plain(output: str) -> str:
    """Output without terminal styling. On GitHub Actions Typer forces Rich colours on, and the
    styling splits option names ("--baselines" becomes "-" + "-baselines" in separate codes)."""
    return ANSI.sub("", output)


@pytest.fixture(autouse=True)
def _in_repo(repo: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(repo)


def test_check_config() -> None:
    result = runner.invoke(app, ["check-config"])
    assert result.exit_code == 0, result.output
    assert "run v1: OK" in plain(result.output)


def test_sources_lists_registry() -> None:
    result = runner.invoke(app, ["sources"])
    assert result.exit_code == 0, result.output
    assert "clinvar" in plain(result.output)


@pytest.mark.parametrize("step", ["l3", "l4", "l5", "l6", "evaluate", "l7"])
def test_every_layer_is_a_command(step: str) -> None:
    result = runner.invoke(app, [step, "--help"])
    assert result.exit_code == 0, result.output


def test_l3_rejects_unknown_steps() -> None:
    result = runner.invoke(app, ["l3", "bogus"])
    assert result.exit_code != 0


def test_compare_is_a_command() -> None:
    result = runner.invoke(app, ["compare", "--help"])
    assert result.exit_code == 0, result.output
    assert "--baselines" in plain(result.output)


@pytest.mark.parametrize("step", [["l2"], ["l3", "plan"], ["l1"], ["fetch-regions", "gnomad"]])
def test_runs_reusing_upstream_data_refuse_to_make_their_own(step: list[str]) -> None:
    result = runner.invoke(app, [*step, "--config", "configs/run_v1_1_off.yaml"])
    assert result.exit_code != 0
    assert "reuses Layers 0-3 from run v1" in plain(result.output)
