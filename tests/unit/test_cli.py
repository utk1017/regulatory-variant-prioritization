from __future__ import annotations

from pathlib import Path

import pytest
from typer.testing import CliRunner

from regvar.cli import app

runner = CliRunner()


@pytest.fixture(autouse=True)
def _in_repo(repo: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(repo)


def test_check_config() -> None:
    result = runner.invoke(app, ["check-config"])
    assert result.exit_code == 0, result.output
    assert "run v1: OK" in result.output


def test_sources_lists_registry() -> None:
    result = runner.invoke(app, ["sources"])
    assert result.exit_code == 0, result.output
    assert "clinvar" in result.output


@pytest.mark.parametrize("step", ["l3", "l4", "l5", "l6", "evaluate", "l7"])
def test_every_layer_is_a_command(step: str) -> None:
    result = runner.invoke(app, [step, "--help"])
    assert result.exit_code == 0, result.output


def test_l3_rejects_unknown_steps() -> None:
    result = runner.invoke(app, ["l3", "bogus"])
    assert result.exit_code != 0
